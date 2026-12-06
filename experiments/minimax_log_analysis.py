"""MV-13 part 1: failure analysis of the MV-10 run logs (no provider call). Unwired by design (MV-13 names it).

Reads the run's private ``main.jsonl`` and ``dev.jsonl`` and re-renders each main-draw prompt with the harness's own
functions at the frozen draw (freeze 1 and freeze 2). Prints counts only: no sentence, heading or document name.
Also recounts the sections and documents still eligible once the 60 drawn sections are excluded (s2.1 rule).

    python -m experiments.minimax_log_analysis --root /work/embed-write/output \
        --out /work/embed-write/output/moves/zones-r313
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import statistics

from experiments import moves_inventory as mi
from experiments import moves_zones as mz


def _t(s):
    return datetime.strptime(s, '%Y-%m-%dT%H:%M:%S%z').timestamp() if s else None


def attempts_of(rows) -> list:
    """One dict per sent attempt: key, provider, task, attempt, sent time, outcome kind, end time (if logged).

    Kinds: 'answered' (parsed), 'refused' (reply the parser refused), 'request failed', 'truncated or empty',
    'capped-unknown' (sent, no result line). A transport error has no end time in the log; its end is estimated
    from the job's next 'sent' minus the harness backoff (BACKOFF x attempt) when a next attempt exists."""
    sent, result = {}, {}
    for r in rows:
        ev = r.get('event')
        k = (r['key'], r.get('attempt'))
        if ev == 'sent':
            sent[k] = r
        elif ev in ('reply', 'failed', 'error'):
            result[k] = r
    out = []
    for (key, a), s in sent.items():
        res = result.get((key, a))
        if res is None:
            kind, end = 'no result', None
        elif res['event'] == 'reply':
            kind, end = 'answered', _t(res.get('at'))
        elif res['event'] == 'failed':
            kind, end = 'refused', _t(res.get('at'))
        else:
            kind = 'request failed' if 'request failed' in res['error'] else 'truncated or empty'
            nxt = sent.get((key, a + 1))
            end = _t(nxt['at']) - mz.BACKOFF * a if nxt else None
        out.append({'key': key, 'provider': s['provider'], 'task': key.split(':')[1], 'attempt': a,
                    'chunk_start': int(key.rsplit(':', 1)[1]), 'sent': _t(s['at']), 'kind': kind, 'end': end})
    return out


def share(rows, pred=lambda a: a['kind'] != 'answered') -> dict:
    n = len(rows)
    f = sum(pred(a) for a in rows)
    return {'attempts': n, 'failed': f, 'share': round(f / n, 3) if n else None}


def table(atts, by) -> dict:
    groups = defaultdict(list)
    for a in atts:
        groups[by(a)].append(a)
    return {str(k): {**share(v), 'kinds': dict(Counter(a['kind'] for a in v))} for k, v in sorted(groups.items())}


def med(xs):
    return round(statistics.median(xs), 1) if xs else None


def analyse(root, out) -> dict:
    record, f, secs, paths = mz._stage_setup(root, out, None)
    zf, _ = mz.require_zones_freeze(out)
    inv = json.loads(paths['inventory'].read_text(encoding='utf-8'))
    main = [tuple(k) for k in f['main']]
    views = mz.section_views(root, record, secs, main)
    inv_text = mi.render_inventory(inv)
    rows = list(mz._log(Path(out) / 'main.jsonl'))
    atts = attempts_of(rows)
    outcome = {r['key']: r for r in rows if r.get('event') == 'outcome'}
    for a in atts:
        o = outcome.get(a['key'])
        sk = tuple(o['section']) if o else None
        n_items = len(secs[sk]['sentences' if a['task'] == 'moves' else 'paragraphs']) if sk else None
        lim = mz.LIMITS[a['provider']][0 if a['task'] == 'moves' else 1]
        c = (a['chunk_start'], min(a['chunk_start'] + lim, n_items)) if n_items is not None else None
        a['items'] = c[1] - c[0] if c else None
        if c:
            tmpl, lab = (mz.PROMPT_MOVE, inv_text) if a['task'] == 'moves' else (mz.PROMPT_ZONE, zf['rendered'])
            a['chars'] = len(mz.section_prompt(tmpl, views[sk], a['task'], c, lab))
        else:
            a['chars'] = None
    t0 = min(a['sent'] for a in atts)
    res = {'main_attempts': len(atts), 'providers': {}}
    for p in mz.MODELS:
        mine = [a for a in atts if a['provider'] == p]
        chars = sorted(a['chars'] for a in mine if a['chars'])
        q = [chars[int(len(chars) * x)] for x in (0.25, 0.5, 0.75)] if chars else []
        res['providers'][p] = {
            'all': {**share(mine), 'kinds': dict(Counter(a['kind'] for a in mine))},
            'by_task': table(mine, lambda a: a['task']),
            'by_task_attempt': table(mine, lambda a: f"{a['task']} attempt {a['attempt']}"),
            'by_task_items': table(mine, lambda a: f"{a['task']} items {a['items']}"),
            'prompt_chars_quartiles': q,
            'by_task_prompt_chars_quartile': table(
                [a for a in mine if a['chars']],
                lambda a: f"{a['task']} q{sum(a['chars'] > x for x in q) + 1}"),
            'by_ten_minutes': table(mine, lambda a: f"{int((a['sent'] - t0) // 600) * 10:02d}-min"),
            'elapsed_seconds_median': {
                k: {'median': med([a['end'] - a['sent'] for a in mine if a['kind'] == k and a['end']]),
                    'n_with_end': sum(1 for a in mine if a['kind'] == k and a['end']),
                    'n': sum(1 for a in mine if a['kind'] == k),
                    'max': max([a['end'] - a['sent'] for a in mine if a['kind'] == k and a['end']], default=None)}
                for k in ('answered', 'refused', 'request failed', 'truncated or empty')},
        }
    dev = list(mz._log(Path(out) / 'dev.jsonl'))
    datts = attempts_of(dev)
    res['dev'] = {p: {**share([a for a in datts if a['provider'] == p]),
                      'kinds': dict(Counter(a['kind'] for a in datts if a['provider'] == p))} for p in mz.MODELS}
    res['remaining'] = remaining(secs, paths, f)
    return res


def remaining(secs, paths, f) -> dict:
    """Eligible sections and documents (harness's rule) once the 60 sections of MV-10's three draws are excluded."""
    keys = mz.eligible(secs)
    area_of = mz.areas_of(paths['frame.jsonl'])
    drawn = {tuple(k) for n in ('development', 'main', 'reread') for k in f[n]}
    left = [k for k in keys if k not in drawn]
    docs = Counter(d for d, _ in left)
    per_area = defaultdict(lambda: {'sections': 0, 'documents': 0})
    for d, n in docs.items():
        per_area[area_of[d]]['sections'] += n
        per_area[area_of[d]]['documents'] += 1
    return {'eligible_before': len(keys), 'drawn': len(drawn), 'drawn_in_eligible': len(drawn & set(keys)),
            'sections_left': len(left), 'documents_left': len(docs),
            'documents_with_one_section_left': sum(1 for n in docs.values() if n == 1),
            'sections_left_in_8_largest_documents': sum(n for _, n in docs.most_common(8)),
            'per_area': dict(sorted(per_area.items()))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    print(json.dumps(analyse(a.root, a.out), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
