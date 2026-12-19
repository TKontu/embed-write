"""MV-132 Step 1b (D-149): a second trial for DeepSeek and Kimi, whose first one failed for technical reasons.

Caller: its own command line (unwired in product code by design, D-138 item 2)::

    python -m experiments.d149_judges_second_trial freeze | verify-freeze          (no request)
    python -m experiments.d149_judges_second_trial admission --allow-cloud
    python -m experiments.d149_judges_second_trial score-admission [--close]
    python -m experiments.d149_judges_second_trial use-one --allow-cloud
    python -m experiments.d149_judges_second_trial use-two --allow-cloud
    python -m experiments.d149_judges_second_trial score-uses [--close]            (the one score of the row)

Everything is the first module's (``d138_outside_judges``): sentences, prompts, private-text guard, bars, votes, figures,
seal. Two things change, for these two judges only: what counts as thinking, and the reply limit. MiniMax stays with the
first module and its folder; this one writes only to ``second/`` in it. LLM-built and provisional.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as old
from experiments import trial_provider as tp

SECOND = ('deepseek', 'kimi')
THINKING_MOST = 4  # reasoning tokens: an empty thinking block is counted with one or so, and four hold no reasoning
REPLY_LIMIT, FIRST_LIMIT = 1024, old.MAX_TOKENS
PHASES = {'admission': ('admission',), 'one': ('use_one', 'use_one_c2'), 'two': ('use_two',)}  # phase -> parts of the budget
BASIS = old.BASIS + (
    f' DeepSeek and Kimi had a second trial (D-149). What counts as thinking (now a thought, a thinking tag or more than '
    f'{THINKING_MOST} reasoning tokens) and the reply limit (now {REPLY_LIMIT} tokens) were changed for these two after their '
    'first trial had failed and before any label quality of theirs had been seen. MiniMax was admitted by the first trial and '
    f'reads with a reply limit of {FIRST_LIMIT} tokens.')


@dataclass(frozen=True)
class Paths(old.Paths):
    out: Path = old.PATHS.out / 'second'
    record: Path = old.REPO / 'experiments' / 'preregistration' / 'd149_judges_second_trial.json'
    first: old.Paths = old.PATHS


PATHS = Paths()


# --- what changes in a request ---------------------------------------------------------------------------------------

def _reasoning(raw: bytes) -> tuple[int | None, bytes]:
    """(reasoning tokens as the provider counts them, the reply with a count of up to ``THINKING_MOST`` set to 0). The first
    module takes every other count for thinking."""
    try:
        data = json.loads(raw)
        its = data['usage']['completion_tokens_details']
        n = tp._count(its['reasoning_tokens'])
    except (ValueError, KeyError, TypeError, IndexError):
        return None, raw
    if n is None or n <= THINKING_MOST:
        its['reasoning_tokens'] = 0
        raw = json.dumps(data).encode('utf-8')
    return n, raw


class Cloud(old.Cloud):
    """The first client, with its guard, its ledger and its one place that sends."""

    def _read(self, judge: str, rid: int, raw: bytes, key: str) -> dict:
        n, raw = _reasoning(raw)
        self.ledger.reasoning[rid] = n
        return super()._read(judge, rid, raw, key) | dict(reasoning_tokens=n)


class Ledger(old.Ledger):
    """The first ledger, with the reasoning tokens of every settled reply."""

    def __init__(self, path: Path, caps: dict):
        super().__init__(path, caps)
        self.reasoning = {}

    def settle(self, rid: int, usd: float, **counts) -> None:
        if rid in self.reasoning:
            counts['reasoning_tokens'] = self.reasoning.pop(rid)
        super().settle(rid, usd, **counts)


# --- the money of both ledgers, only read ----------------------------------------------------------------------------

def _rows(out: Path) -> list[dict]:
    """A ledger's lines, without a last one that is just being written. ``old.Ledger`` would cut that one off."""
    path = out / 'ledger.jsonl'
    data = path.read_bytes() if path.is_file() else b''
    return [json.loads(x) for x in data[:data.rfind(b'\n') + 1].split(b'\n') if x.strip()]


def _usd(rows: list[dict]) -> dict[tuple[str, str], float]:
    """(phase, judge) -> USD; the last line of a request counts."""
    last, out = {r['id']: r for r in rows}, defaultdict(float)
    for r in last.values():
        out[r['phase'], r['judge']] += r['usd']
    return out


def _money(paths: Paths, judges) -> dict:
    """In the form of ``old.money``, for some judges. The tokens of DeepSeek and Kimi are those of the second trial; their
    first one is in the dollars."""
    both = [[r for r in _rows(p.out) if r['judge'] in judges] for p in (paths.first, paths)]
    usd, tokens = [_usd(rows) for rows in both], {}
    for j in judges:
        its = [r for r in both[j in SECOND] if r['judge'] == j]
        tokens[j] = dict(
            requests=sum(r['event'] == 'reserve' for r in its), http_429=sum(r.get('http') == 429 for r in its),
            **{k: sum(r.get(k) or 0 for r in its) for k in ('prompt_tokens', 'cached_tokens', 'completion_tokens')},
            longer_than_128=sum((r.get('completion_tokens') or 0) > FIRST_LIMIT for r in its),
            reasoning_tokens_most=max((r.get('reasoning_tokens') or 0 for r in its), default=0),
            usd=round(sum(x for (_, who), x in usd[j in SECOND].items() if who == j), 6))
    return dict(money=dict(
        spent_usd=round(sum(sum(x.values()) for x in usd), 6), first_ledger_usd=round(sum(usd[0].values()), 6),
        second_ledger_usd=round(sum(usd[1].values()), 6), row_stop_usd=_ROW_USD, before_this_row_usd=old.PRIOR_USD,
        by_phase={p: round(sum(x for its in usd for (q, _), x in its.items() if q == p), 6) for p in PHASES}), tokens=tokens)


# --- the one place that changes the first module ---------------------------------------------------------------------

_ROW_USD, _JUDGES, _verify, _journal, _stops, _admitted = (
    old.ROW_USD, old.JUDGES, old.verify_freeze, old._journal, old._stops, old._admitted)


@contextlib.contextmanager
def _changed(**values):
    """The first module's functions with some of its globals replaced; put back at the end, also after a failure."""
    kept = {k: getattr(old, k) for k in values}
    try:
        for k, v in values.items():
            setattr(old, k, v)
        yield
    finally:
        for k, v in kept.items():
            setattr(old, k, v)


def reading(stop_usd: float):
    """For the commands that send: the two judges alone, the new client and limit, and the money that is left for them.
    Both freezes were verified just before, with the first module as it is; here it would see the changed values."""
    return _changed(
        JUDGES={j: _JUDGES[j] for j in SECOND}, MAX_TOKENS=REPLY_LIMIT, ROW_USD=stop_usd, Cloud=Cloud, Ledger=Ledger,
        verify_freeze=lambda paths: None, money=lambda paths: _money(paths, SECOND),
        _admitted=lambda paths: [j for j in _admitted(paths) if j in SECOND])


def scoring(judges=tuple(_JUDGES)):
    """For the commands that score: all three judges, each from its own folder. Nothing is sent. ``judges``: whose money."""
    def home(paths, judge):
        return paths if judge in SECOND else paths.first
    return _changed(
        BASIS=BASIS, verify_freeze=lambda paths: None, money=lambda paths: _money(paths, judges),
        _journal=lambda paths, phase, judge: _journal(home(paths, judge), phase, judge),
        _stops=lambda paths: [s for p in (paths.first, paths) for s in _stops(p) if home(paths, s['judge']) is p])


# --- the commands ----------------------------------------------------------------------------------------------------

def _stop_usd(paths: Paths) -> float:
    return d132._load(paths.record)['budget']['second_stop_usd']


def admission(paths: Paths, *, allow_cloud: bool) -> dict:
    verify_freeze(paths)
    with reading(_stop_usd(paths)):
        return old.admission(paths, allow_cloud=allow_cloud)


def score_admission(paths: Paths, *, close: bool = False) -> dict:
    """Over all three judges: MiniMax's figures are made again from its own journal and must be those it was admitted with."""
    verify_freeze(paths)
    with scoring(SECOND):
        first = old.figures(old._done(paths, 'admission', 'minimax'), old.admission_jobs(d132._load(paths.out / 'plan.json')))
        if first != d132._load(paths.first.out / 'admission.json')['figures']['minimax']:
            raise SystemExit("refused: MiniMax's journal does not give the figures it was admitted with")
        return old.score_admission(paths, close=close)


def use_one(paths: Paths, *, allow_cloud: bool, lost: str | None = None) -> dict:
    verify_freeze(paths)
    with reading(_stop_usd(paths)):
        return old.use_one(paths, allow_cloud=allow_cloud, lost=lost)


def use_two(paths: Paths, *, allow_cloud: bool, lost: str | None = None, ruling: str | None = None) -> dict:
    verify_freeze(paths)
    held = paths.first.out / 'use-two.json'
    with reading(_stop_usd(paths)):
        if held.is_file() and held.read_bytes() != d132._json_bytes(old._two(paths, ruling)):
            raise SystemExit("refused: MiniMax's use-two.json holds another wording or other pairs")
        return old.use_two(paths, allow_cloud=allow_cloud, lost=lost, ruling=ruling)


def score_uses(paths: Paths, *, close: bool = False, ruling: str | None = None) -> dict:
    """The row's one result, over every admitted judge. Refused, before a journal is opened, until MV-127's wording is final."""
    verify_freeze(paths)
    held, ruled = paths.first.out / 'use-two.json', 'round-1-not-measured'
    with scoring():
        if held.is_file():  # MiniMax's pairs stand for the row too if neither of the two others was admitted
            old.mv127_end(paths.mv127, ruling or (ruled if d132._load(held)['status'] == ruled else None))
            d132.put(paths.out / 'use-two.json', held.read_bytes())
        return old.score_uses(paths, close=close, ruling=ruling)


# --- the freeze ------------------------------------------------------------------------------------------------------

def _first_trial(paths: Paths, plan: dict) -> dict:
    """Counts of the two stored trials, whose prompts must be the ones that are sent now. No label is looked at."""
    jobs = old.admission_jobs(plan)['trial']
    views, arms = old.Public(paths.ood01).sections, d132.build_arms()
    want = {j['job_key']: d132._sha(old.judge_prompt(j['wording'], views[tuple(j['place'][:2])], j['place'][2], arms).encode(
        'utf-8')) for j in jobs}
    spent, out = _usd(_rows(paths.first.out)), {}
    for j in SECOND:
        path = _journal(paths.first, 'admission', j)
        rows = d132.load_journal(path)[0]
        if {k: r['prompt_sha256'] for k, r in rows.items()} != want:
            raise SystemExit(f'refused: the first trial of {j} had another prompt or is not whole')
        out[j] = dict(calls=len(rows), parsed=sum(r['label'] is not None for r in rows.values()),
                      errors=dict(Counter(r['error'] for r in rows.values() if r['error'])),
                      usd=round(spent['admission', j], 6), sha256=d132._sha(path.read_bytes()))
    return out


def _build(paths: Paths) -> tuple[bytes, bytes]:
    """(plan, record). The first freeze is verified first, with the first module as it is."""
    held, first = _verify(paths.first), d132._load(paths.first.record)
    closed = paths.first.out / 'admission.json'
    if not closed.is_file():
        raise SystemExit('refused: the first admission is not closed')
    ended = d132._load(closed)
    if ended['judges'] != ['minimax'] or any('trial' not in ended['failed'].get(j, ()) for j in SECOND):
        raise SystemExit('refused: the first admission did not end with MiniMax alone and two failed trials')
    plan = (paths.first.out / 'plan.json').read_bytes()
    trial, parts = _first_trial(paths, json.loads(plan)), [p for its in PHASES.values() for p in its]
    aside = sum(first['budget'][p]['minimax']['cap_usd'] for p in parts)
    used = sum(x['usd'] for x in trial.values())
    budget = {p: {j: first['budget'][p][j] for j in SECOND} for p in parts}
    requests = {j: sum(budget[p][j]['requests'] for p in parts) for j in SECOND}
    record = {
        'status': 'frozen', 'row': 'MV-132', 'decision': 'D-149, with D-138, D-139, D-145, D-146', 'gate': 'd149_judges_second_trial',
        'provisional': True, 'not_a_gate_pass': True, 'basis': BASIS, 'limits': first['limits'], 'requests_sent': 0,
        'gpu_used': False, 'cloud_spend_usd': 0.0,
        'first_record_sha256': held['record_sha256'], 'plan_sha256': held['plan_sha256'],
        'first_admission_sha256': d132._sha(closed.read_bytes()), 'first_trial': trial,
        'judges': {j: x | dict(trial='second' if j in SECOND else 'first', max_reply_tokens=REPLY_LIMIT if j in SECOND else FIRST_LIMIT)
                   for j, x in first['judges'].items()},
        'thinking': dict(reasoning_tokens_most=THINKING_MOST, rule=(
            f'A reply holds thinking if reasoning_content is not empty, or its text has a thinking tag, or more than '
            f'{THINKING_MOST} reasoning tokens are counted. The count of every settled reply is stored.')),
        'unchanged': 'The sentences, finished prompts, guard, parser, votes, bars, uses, figures and the seal of D-146 item 5 are '
                     "the first module's; its record pins them. No trial row is used again.",
        'bars': old.BARS, 'one_repair_only': 'A judge that fails now is out for this row.', 'ends': list(old.ENDS),
        'one_score': 'Only score-uses of this module is run. It reads both folders. MiniMax is read by the first module alone, use '
                     'two and an amended wording included.',
        'budget': budget | dict(
            estimate_usd_by_judge={j: first['budget']['estimate_usd_by_judge'][j] for j in SECOND},
            estimate_usd=round(sum(first['budget']['estimate_usd_by_judge'][j] for j in SECOND), 2),
            every_reply_at_the_limit_adds_usd={j: round(
                requests[j] * (REPLY_LIMIT - old.EST_REPLY_TOKENS) * old.JUDGES[j]['usd']['output'] / 1e6, 2) for j in SECOND},
            row_stop_usd=old.ROW_USD, set_aside_for_minimax_usd=round(aside, 4), first_trials_usd=round(used, 6),
            second_stop_usd=round(old.ROW_USD - aside - used, 4),
            rule="cap_usd, 3 times the estimate, stops a judge in a phase; second_stop_usd stops the two together. It is the row's "
                 "stop without MiniMax's full caps and without what the first ledger holds for these two. use_one_c2 is spent only "
                 'if MV-127 ends with C2 and is not in estimate_usd.'),
        'commands': commands(), 'code_sha256': {
            'experiments/d149_judges_second_trial.py': d132._sha(Path(__file__).read_bytes())}}
    return plan, d132._json_bytes(record)


def freeze(paths: Paths) -> dict:
    if (paths.out / 'run').exists():
        raise SystemExit('refused: a run exists; the freeze comes before it')
    plan, record = _build(paths)
    d132.put(paths.out / 'plan.json', plan)
    paths.record.write_bytes(record)
    held = json.loads(record)
    return dict(record_sha256=d132._sha(record), first_trial=held['first_trial'], budget=held['budget'])


def verify_freeze(paths: Paths) -> dict:
    """Verify the first freeze, build this one again and refuse any difference."""
    plan, record = _build(paths)
    for path, data in ((paths.out / 'plan.json', plan), (paths.record, record)):
        if not path.is_file() or path.read_bytes() != data:
            raise SystemExit(f'refused: {path.name} is missing or differs from this code and its inputs')
    return dict(ok=True, record_sha256=d132._sha(record), first_record_sha256=d132._sha(paths.first.record.read_bytes()))


def commands() -> list[dict]:
    """Every command that is left for the row, in order, with its condition and how to check it."""
    real = old.Paths()
    first, second = real.out, real.out / 'second'
    new, was, send = 'd149_judges_second_trial', 'd138_outside_judges', ' --allow-cloud'

    def run(minutes, module, args, n=1, deadline=None):
        env = f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'
        who = 'second' if module == new else 'minimax'
        until = f'timeout -s TERM {deadline}m ' if deadline else ''
        return (f'/work/gpuqueue/bin/gq run -c cpu:{n} -e {minutes}m -n "embed-write MV-132 {who} {args.split()[0]}" -- env '
                f'{env} {until}/work/embed-write/.venv/bin/python -m experiments.{module} {args}')
    resume = 'After its deadline the same command resumes'
    its = [
        ('the audit of this freeze is posted and the pull request is merged; one worktree of its own at that base',
         'gh pr view <the pull request of lane A600> --json state,comments', run(3, new, 'verify-freeze')),
        ('verify-freeze is ok. The run of MiniMax may go on beside it', f'ls {second}/plan.json; {second}/admission.json is absent',
         run(30, new, 'admission' + send, deadline=90)),
        (f'admission has ended. {resume}; if a judge is still open then, add --close, which gives it up for good',
         'the command refuses and names the judge that is open', run(3, new, 'score-admission')),
        ('the second admission is closed with DeepSeek or Kimi in it', f'ls {second}/admission.json; the command refuses without it',
         run(120, new, 'use-one' + send, deadline=360)),
        ("MiniMax, by the first module: its use one has ended, and MV-127's round 1 has its final score with D-143's count stated",
         f'ls {real.mv127}/results-round-1.json; the lock {first}/cloud.lock is free', run(20, was, 'use-two' + send, deadline=60)),
        ("the second use one has ended, and MV-127's round 1 has its final score with D-143's count stated; a ruling, if any, is the same "
         'for both modules', f'ls {real.mv127}/results-round-1.json; the command refuses other pairs than in {first}/use-two.json',
         run(20, new, 'use-two' + send, deadline=60)),
        ('only if MV-127 has ended with C2: MiniMax reads it by the first module', f'ls {real.mv127}/results-round-2.json',
         run(20, was, 'use-one' + send, deadline=120)),
        ('only if MV-127 has ended with C2: the two others read it', f'ls {real.mv127}/results-round-2.json',
         run(40, new, 'use-one' + send, deadline=120)),
        ("MV-127's wording is final, round 2 included; all reading commands of both modules have ended; score-uses of the first module "
         f'is never run. --ruling with one of {", ".join(old.RULINGS)} only where the planner has ruled so. --close only if a judge '
         'has finished every use that was begun', 'the command refuses, and names the round or the judge that is open',
         run(5, new, 'score-uses', 2))]
    return [dict(condition=c, check=k, command=x) for c, k, x in its]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'admission', 'score-admission', 'use-one', 'use-two', 'score-uses'):
        p = sub.add_parser(name)
        if name in ('admission', 'use-one', 'use-two'):
            p.add_argument('--allow-cloud', action='store_true')
        if name in ('score-admission', 'score-uses'):
            p.add_argument('--close', action='store_true')
        if name in ('use-one', 'use-two'):
            p.add_argument('--lost', choices=SECOND)
        if name in ('use-two', 'score-uses'):
            p.add_argument('--ruling', choices=old.RULINGS if name == 'score-uses' else old.RULINGS[:1])
    given = vars(ap.parse_args(argv))
    act = {'freeze': freeze, 'verify-freeze': verify_freeze, 'admission': admission, 'score-admission': score_admission,
           'use-one': use_one, 'use-two': use_two, 'score-uses': score_uses}[given.pop('command')]
    print(json.dumps(act(PATHS, **given), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
