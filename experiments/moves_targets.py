"""MV-20 analysis CLI, unwired by design. Only freeze runs before independent review.

All stages use the same reconstructed draw and prompts. Only smoke, cloud, local and
control can create a transport. Smoke includes the local reader and needs its lease.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp

GATE = 'moves_targets'
ROOT, OUT = mv18.ROOT, mv18.OUT.with_name('mv20-r313')
LOCAL = budget._reader.zrl  # MV-19's isolated copy of the unchanged client, with its frozen budget.
BASE, ALIAS = mv18.BASE, budget.ALIAS
EXPECTED = dict(sections=918, documents=48, sentences=18127)
DRAW_SIZE, DRAW_SEED, BOOT_SEED, DRAWS = 40, 10301, 91000120, 2000
CAPS = {'cloud': 600, 'local': 450, 'control': 450}
SMOKE_CAPS = {'cloud': 6, 'local': 2}
PROVIDER = {'M': 'minimax', 'R': 'minimax', 'D': 'deepseek'}
STAGES = {'smoke': ('smoke_L', 'smoke_M', 'smoke_D'), 'cloud': ('M', 'D', 'R'),
          'local': ('L',), 'control': ('C',)}
READINGS = ('the readers do not answer steadily', 'the display still loses targets',
            'sentence moves hold in section context', 'sentence moves do not hold in section context',
            'cannot tell at this size')


@dataclass(frozen=True)
class Job:
    section: tuple
    chunk: tuple
    prompt: str


@dataclass
class Plan:
    snapshot: dict
    jobs: dict
    rows: list
    names: list
    source_record: dict


def _draw(sections, freezes):
    spent = {tuple(key) for f in freezes for part in ('development', 'main', 'reread') for key in f[part]}
    by_doc = defaultdict(list)
    for key, s in sorted(sections.items()):
        if key not in spent and 10 <= len(s['sentences']) <= 40 and len(s['paragraphs']) >= 3:
            by_doc[key[0]].append(key)
    counts = dict(documents=len(by_doc), sections=sum(map(len, by_doc.values())),
                  sentences=sum(len(sections[k]['sentences']) for keys in by_doc.values() for k in keys))
    if counts != EXPECTED:
        raise SystemExit(f'refused: population counts {counts} differ from {EXPECTED}')
    rng = np.random.default_rng(DRAW_SEED)
    docs = sorted(by_doc)
    selected = rng.choice(len(docs), DRAW_SIZE, replace=False)
    draw = []
    for i in selected:
        choices = by_doc[docs[i]]
        draw.append(choices[rng.integers(0, len(choices))])
    return counts, draw


def _frame(view):
    return [mz.norm(text) for p in view['paragraphs'] for text in p['frame']]


def _prompt(view, chunk, inventory, reader):
    if reader == 'C':
        return mz.section_prompt(mz.PROMPT_MOVE, view, 'moves', chunk, inventory, dot=True)
    heading = ' '.join(str(view.get('heading') or '(none)').split())
    context = '\n\n'.join([f'Heading: {heading}', *(mz.norm(p['text']) for p in view['paragraphs'])])
    targets = _frame(view)[slice(*chunk)]
    lines = [f'{i}. SENTENCE: {text}' for i, text in enumerate(targets, 1)]
    items = context + '\n\nSentences to label:\n' + '\n'.join(lines) + '\n'
    return mz.PROMPT_MOVE.replace('{inventory}', inventory).replace('{items}', items)


def _digest(jobs):
    digest = hashlib.sha256()
    for job in jobs:
        raw = job.prompt.encode('utf-8')
        digest.update(len(raw).to_bytes(8, 'big'))
        digest.update(raw)
    return digest.hexdigest()


def _module_hash():
    return mz.ec.sha256(__file__)


def _build(root):
    source = root / 'moves/zones2-r313'
    rec, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    first = json.loads(paths['mv10_freeze'].read_bytes())
    counts, main = _draw(sections, (first, f))
    reread = main[:10]
    practice = [tuple(f['development'][0])]
    views = mz.section_views(root, rec, sections, main + practice)
    inv = json.loads(paths['inventory'].read_bytes())
    inventory = mi.render_inventory(inv)
    mv09 = mz.mv09_excluded(paths['mv09_freeze'])
    rows = []
    for key in main:
        texts = _frame(views[key])
        frequencies = Counter(texts)
        for pos, (sid, text) in enumerate(zip(sections[key]['sentences'], texts, strict=True)):
            rows.append(dict(section=key, doc=mz.doc_key(key[0]), sid=sid, pos=pos,
                             repeated=frequencies[text] > 1, mv09=sid in mv09))
    jobs = {}
    for arms in STAGES.values():
        for arm in arms:
            smoke = arm.startswith('smoke_')
            reader = arm.removeprefix('smoke_')
            width = mz.LIMITS[PROVIDER.get(reader, 'minimax')][0]
            jobs[arm] = []
            keys = practice if smoke else (reread if arm == 'R' else main)
            for key in keys:
                chunks = mz.chunks(len(sections[key]['sentences']), width)
                for chunk in chunks[:1] if smoke else chunks:
                    jobs[arm].append(Job(key, chunk, _prompt(views[key], chunk, inventory, reader)))

    modules = (mz, mi, mv18, budget, LOCAL, tp)
    inputs = {k: mz.record_input(rec, k, root)[1] for k in paths}
    inputs['mv16_freeze'] = mz.ec.sha256(source/'freeze.json')
    settings = {p: dict(model=tp.PROVIDERS[p][2], temperature=0, max_tokens=tp.MAX_TOKENS, timeout=120,
                        reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for p in mz.MODELS}
    snapshot = dict(row='MV-20', module_sha256=_module_hash(),
                    reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules},
                    inputs_sha256=inputs, ep52_files_sha256=f['ep52_files_sha256'],
                    mv16_record_sha256=f['record_sha256'], counts=counts,
                    main=list(map(list, main)), reread=list(map(list, reread)), smoke=list(map(list, practice)),
                    sentences=len(rows), jobs={a: len(js) for a, js in jobs.items()},
                    prompts_sha256={a: _digest(js) for a, js in jobs.items()},
                    cloud=settings, local=dict(base=BASE, alias=ALIAS, timeout=LOCAL.TIMEOUT,
                                               max_tokens=LOCAL.MAX_TOKENS, temperature=0,
                                               presence_penalty=LOCAL.PRESENCE_PENALTY),
                    chunks={p: mz.LIMITS[p][0] for p in mz.MODELS}, attempts=mz.ATTEMPTS,
                    caps=dict(CAPS), smoke_caps=dict(SMOKE_CAPS), draws=DRAWS,
                    seeds=dict(draw=DRAW_SEED, interval=BOOT_SEED, rival_interval=mz.SEED_BOOT, folds=mz.SEED_FOLD))
    return Plan(snapshot, jobs, rows, [m['name'] for m in inv['moves']], rec)


def _publish(path, value):
    """Expose only a complete JSON file and never overwrite an existing artifact."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
        try:
            json.dump(value, fh, indent=2, allow_nan=False)
            fh.write('\n')
            fh.flush()
            os.fsync(fh.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def freeze(root=ROOT, out=OUT):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    _publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if record.get('alias') != ALIAS or 'D-078' not in str(record.get('opt_in', '')):
        raise SystemExit('refused: alias or D-078 opt_in differs')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != _module_hash():
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build(root)
    if plan.snapshot != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


def _bucket(arm):
    reader = arm.removeprefix('smoke_')
    if reader in PROVIDER:
        return 'cloud'
    return 'control' if reader == 'C' else 'local'


def _events(out, digest):
    path = out/'requests.jsonl'
    if not path.exists():
        return []
    events = []
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            if not line.endswith('\n'):
                raise SystemExit('refused: incomplete request journal')
            row = json.loads(line)
            if row['freeze_sha256'] != digest:
                raise SystemExit('refused: journal belongs to another freeze')
            events.append(row)
    return events


def _ready(client):
    state, seen = LOCAL.loaded(client, ALIAS)
    occupied = any(r['model'] != ALIAS and LOCAL.card_of(r['model']) in (None, LOCAL.CARD)
                   for r in seen['running'].get('running', []))
    if state not in LOCAL.SENDABLE or occupied:
        raise SystemExit(f'waiting: card occupied or {state}')


def _send(stage, plan, out, digest, events, lease, env_file, sleep):
    outcomes = {(r['arm'], r['job']): r['labels'] for r in events if r['event'] == 'outcome'}
    if stage != 'smoke' and not all((a, 0) in outcomes and None not in outcomes[a, 0] for a in STAGES['smoke']):
        raise SystemExit('refused: successful smoke required')
    sent = Counter((r['arm'], r['job']) for r in events if r['event'] == 'sent')
    replies = Counter((r['arm'], r['job']) for r in events if r['event'] == 'attempt')
    used, smoke_used = Counter(), Counter()
    for (arm, _), n in sent.items():
        used[_bucket(arm)] += n
        if arm.startswith('smoke_'):
            smoke_used[_bucket(arm)] += n
    client = None
    clouds = {}
    with (out/'requests.jsonl').open('a', encoding='utf-8') as log:
        def write(event, **fields):
            row = dict(event=event, arm=arm, job=i, attempt=attempt, freeze_sha256=digest, at=mz._now(),
                       lease_id=lease if bucket != 'cloud' else None, **fields)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            os.fsync(log.fileno())

        for arm in STAGES[stage]:
            reader = arm.removeprefix('smoke_')
            bucket = _bucket(arm)
            for i, job in enumerate(plan.jobs[arm]):
                key = (arm, i)
                if key in outcomes:
                    if stage == 'smoke' and None in outcomes[key]:
                        raise SystemExit('stopped: smoke fault requires review')
                    continue
                # A sent line reserves capacity even if the process dies before recording the reply.
                attempt = replies[key] + 1
                losses = 0
                while attempt <= mz.ATTEMPTS:
                    if used[bucket] >= CAPS[bucket]:
                        return dict(complete=False, stop=f'{bucket} cap; planner decision', requests=used[bucket])
                    if stage == 'smoke' and smoke_used[bucket] >= SMOKE_CAPS[bucket]:
                        return dict(complete=False, stop=f'{bucket} smoke ceiling of {SMOKE_CAPS[bucket]}; planner decision',
                                    requests=used[bucket])
                    if bucket == 'cloud':
                        provider = PROVIDER[reader]
                        if provider not in clouds:
                            clouds[provider] = tp.cloud_model(provider, **mz.SETTINGS_2[provider])
                        model = clouds[provider]
                    else:
                        if client is None:
                            client = LOCAL.Client(BASE, env_file)
                            if client.ep['gateway'] and not client.key:
                                raise SystemExit('refused: no gateway credential')
                        _ready(client)
                    write('sent')
                    used[bucket] += 1
                    if stage == 'smoke':
                        smoke_used[bucket] += 1
                    cut = False
                    if bucket == 'cloud':
                        try:
                            text = model(job.prompt, temperature=0)
                        except tp.TrialProviderError as exc:
                            if not exc.retryable:
                                raise SystemExit('refused: credential') from None
                            meta = model.last_failure_meta or {}
                            kind = meta.get('kind')
                            # Only a received reply uses an attempt. A 200 body without choices is a provider
                            # error (rate limit, quota), so it counts as a transport loss.
                            if kind not in ('not_json', 'invalid_content', 'empty', 'length'):
                                losses += 1
                                if losses == 3:
                                    seen = ', '.join(f'{k} {meta[k]}' for k in ('kind', 'http_status', 'provider_code')
                                                     if k in meta)
                                    return dict(complete=False, stop='waiting: three consecutive cloud transport failures'
                                                f' ({provider}: {seen or "unknown"})', requests=used[bucket])
                                sleep(mz.BACKOFF * losses)
                                continue
                            cut = kind == 'length'
                            text = ''
                    else:
                        try:
                            reply = client.chat(ALIAS, job.prompt)
                        except LOCAL.EndpointDown as exc:
                            raise SystemExit(f'waiting: {exc}') from None
                        text, cut = reply['text'], reply['cut']
                    n = job.chunk[1] - job.chunk[0]
                    labels = mz.parse_labels(text or '', n, plan.names) if not cut else [None] * n
                    ok = None not in labels
                    if ok or attempt == mz.ATTEMPTS:
                        write('outcome', labels=labels if ok else [None]*n, cut=cut)
                        if not ok and stage == 'smoke':
                            raise SystemExit('stopped: smoke fault requires review')
                        break
                    write('attempt', cut=cut)
                    attempt += 1
                    losses = 0
    return dict(complete=True, stage=stage)


def _finite(x):
    return x is not None and math.isfinite(x)


def _fig(rows, pair, *, move=None, documents=None):
    """MV-18's percentile interval, retaining undefined draws as NaN for paired differences."""
    rows = [r for r in rows if all(r.get(reader) is not None for reader in pair)]
    docs = sorted({r['doc'] for r in rows}) if documents is None else documents
    dense = {doc: i for i, doc in enumerate(docs)}
    idx = np.array([dense[r['doc']] for r in rows], dtype=int)
    a, b = ([r[reader] for r in rows] for reader in pair)
    if move is not None:
        a, b = [v == move for v in a], [v == move for v in b]
    a, b = np.asarray(a, object), np.asarray(b, object)
    point = mi.kappa(a, b)
    samples = np.full(DRAWS, np.nan)
    rng = np.random.default_rng(BOOT_SEED)
    if rows:
        n = len(docs)
        for i, draw in enumerate(rng.integers(0, n, size=(DRAWS, n))):
            samples[i] = mi.kappa(a, b, np.bincount(draw, minlength=n)[idx])
    return dict(n=len(rows), documents=len(set(idx)), kappa=point if _finite(point) else None,
                **_interval(samples)), samples


def _interval(samples):
    valid = samples[np.isfinite(samples)]
    return dict(interval=np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None],
                left_out=len(samples)-len(valid))


def _pairs(rows):
    scopes = dict(all=rows, early=[r for r in rows if r['pos'] < 5], late=[r for r in rows if r['pos'] >= 5])
    return {p: {s: _fig(rs, p)[0] for s, rs in scopes.items()} for p in mv18.PAIRS}


def _decision(unanswered, pairs):
    steady = [p for p in ('LM', 'LD') if all(unanswered[x] <= .10 for x in p)]
    holding, located = [], []
    for p in steady:
        whole = pairs[p]['all']
        k, lo = whole['kappa'], whole['interval'][0]
        if _finite(k) and k >= .55 and _finite(lo) and lo >= .40:
            holding.append(p)
        early, late = (pairs[p][s]['kappa'] for s in ('early', 'late'))
        if _finite(early) and _finite(late) and early - late <= .10:
            located.append(p)
    if not steady:
        return 1, None
    if not holding and not located:
        return 2, None
    if holding:
        return 3, max(holding, key=lambda p: pairs[p]['all']['kappa'])
    if all(_finite(pairs[p]['all']['kappa']) and pairs[p]['all']['kappa'] < .40 for p in steady):
        return 4, None
    return 5, None


def _rivals(root, plan, rows, pair):
    """MV-16's level_readings calls rival_kappas and compares the paired resample difference to zero."""
    ids = [r['section'][0] for r in rows]
    dense = {doc: i for i, doc in enumerate(sorted(set(ids)))}
    scores, coverage = mz.ep52_scores(plan.source_record, root, [r['sid'] for r in rows])
    features = {'ep52': mz.ep52_bins([scores.get(r['sid']) for r in rows])}
    items = dict(a=[r[pair[0]] for r in rows], b=[r[pair[1]] for r in rows],
                 doc=[dense[d] for d in ids], doc_id=ids, section=[r['section'][1] for r in rows])
    got = mz.level_readings(items, [*plan.names, mi.OTHER], mz.resample_counts(len(dense)),
                            mz.fold_of_documents(ids), features, level='moves')
    return {k: got[k] for k in ('rivals', 'reader_beyond_rival', 'rivals_not_beaten', 'agreed')} | {
        'pair': pair, 'ep52_coverage': coverage}


def _consequence(number, holding, compare):
    if number == 3:
        rivals = compare(holding)
        left = rivals['rivals_not_beaten']
        line = 'steady, but says no more than ' + ', '.join(left) if left else 'MV-22'
        return dict(rivals=rivals, consequence=line, next_step='operator decision' if left else 'MV-22')
    line = {1: 'one instrument repair on fresh sections', 2: 'one instrument repair on fresh sections',
            4: 'pivot to paragraph zones as description', 5: 'MV-21'}[number]
    return dict(consequence=line)


def _control(rows):
    both = [r for r in rows if r['C'] is not None and r['D'] is not None]
    docs = sorted({r['doc'] for r in both})
    early, late = [r for r in both if r['pos'] < 5], [r for r in both if r['pos'] >= 5]
    # The drop needs the same resampled documents for both positions, including a
    # document with answered items in just one bin. Its absent bin contributes no votes.
    e, ed = _fig(early, 'CD', documents=docs)
    l, ld = _fig(late, 'CD', documents=docs)
    drop = _interval(ed - ld)
    lo, hi = drop['interval']
    note = 'not computable' if lo is None else (
        "the review's finding did not replicate" if lo <= 0 <= hi else 'interval excludes zero')
    return dict(early=_fig(early, 'CD')[0], late=_fig(late, 'CD')[0],
                drop=dict(kappa_difference=e['kappa']-l['kappa'] if None not in (e['kappa'], l['kappa']) else None,
                          **drop, interpretation=note))


def _beside(rows, names):
    chunks, per_move = {}, {}
    for pair in mv18.PAIRS:
        chunks[pair] = {}
        for reader in pair:
            width = mz.LIMITS[PROVIDER.get(reader, 'minimax')][0]
            groups = defaultdict(list)
            for r in rows:
                groups[r['pos']//width].append(r)
            chunks[pair][reader] = {str(i): _fig(group, pair)[0] for i, group in groups.items()}
        per_move[pair] = {name: _fig(rows, pair, move=name)[0] for name in names}
    shares = {}
    for reader in 'LMDRC':
        votes = Counter(r[reader] for r in rows if r.get(reader) is not None)
        shares[reader] = {name: votes[name]/votes.total() if votes else None for name in names}
    repeated = [r for r in rows if r['repeated']]
    return dict(control=_control(rows), reread=_fig(rows, 'MR')[0], chunks=chunks, per_move=per_move,
                without_mv09=_pairs([r for r in rows if not r['mv09']]), shares_of_answered=shares,
                repeated_sentences=len(repeated), repeated_pairs=_pairs(repeated))


def _read(plan, root, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(r['arm'], r['job']): r['labels'] for r in events if r['event'] == 'outcome'}
    rows = plan.rows
    by_position = {(r['section'], r['pos']): r for r in rows}
    for arm, jobs in plan.jobs.items():
        for i, job in enumerate(jobs):
            if (arm, i) not in outcomes:
                raise SystemExit('refused: a job has no outcome')
            labels = outcomes[arm, i]
            if arm.startswith('smoke_'):
                if None in labels:
                    raise SystemExit('refused: smoke fault requires review')
                continue
            for pos, label in zip(range(*job.chunk), labels, strict=True):
                by_position[job.section, pos][arm] = label
    pairs = _pairs(rows)
    unanswered = {reader: sum(r[reader] is None for r in rows)/len(rows) for reader in 'LMD'}
    number, holding = _decision(unanswered, pairs)
    consequence = _consequence(number, holding, lambda p: _rivals(root, plan, rows, p))
    counts = {}
    for arm in plan.jobs:
        log = [r for r in events if r['arm'] == arm]
        requests = sum(r['event'] == 'sent' for r in log)
        replies = sum(r['event'] in ('attempt', 'outcome') for r in log)
        counts[arm] = dict(requests=requests, attempts=replies,
                           failed_jobs=sum(r['event'] == 'outcome' and None in r['labels'] for r in log),
                           length_cuts=sum(bool(r.get('cut')) for r in log))
    result = dict(row='MV-20', freeze_sha256=digest, sentences=len(rows), unanswered_share=unanswered,
                  reading=READINGS[number-1], holding_pair=holding, pairs=pairs, **consequence,
                  beside=_beside(rows, [*plan.names, mi.OTHER]), counts=counts,
                  lease_ids=sorted({r['lease_id'] for r in events if r.get('lease_id')}))
    _publish(out/'results.json', result)
    return result


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None, *, sleep=time.sleep):
    plan, digest = _confirmed(root, out, record_root)
    lease = os.environ.get('GQ_LEASE', '').strip()
    if stage in ('local', 'control', 'smoke') and not lease:
        raise SystemExit('refused: local reader requires a gq lease')
    with mv18._exclusive(out):
        events = _events(out, digest)
        if stage == 'read':
            return _read(plan, root, out, digest, events)
        return _send(stage, plan, out, digest, events, lease, env_file, sleep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', *STAGES, 'read'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'local', 'control'):
            sub.add_argument('--env-file', type=Path)
    args = parser.parse_args()
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('counts', 'sentences', 'jobs', 'caps')}
    else:
        result = run(args.stage, env_file=getattr(args, 'env_file', None))
        if result.get('stop', '').startswith('waiting:'):
            raise SystemExit(result['stop'])
        if args.stage == 'read':
            result = {'reading': result['reading'], 'consequence': result['consequence']}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
