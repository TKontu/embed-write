"""FL-03: a reference-aware grounds comment, tested once on fresh passages (D-075 item 3, D-076). LLM-built.

LLM-on-LLM throughout: one commenter (deepseek-v4-flash) and one judge (MiniMax-M3), D-019 cloud trial models at
temperature 0; no expert and no operator judges anything. Items: a seeded 60 of EP-43's fresh sample, 30 per kind of
the deepseek critic's stored labels, at most 2 per document per kind. Both prompts are read from
``experiments/grounds_reference_prompts.json`` and checked against their frozen hashes. Commands, in order::

    python -m experiments.grounds_reference freeze   [--out OUT]
    python -m experiments.grounds_reference comment  [--out OUT]   (continues after a stop; re-asks nothing)
    python -m experiments.grounds_reference judge    [--out OUT]   (continues after a stop; re-asks nothing)
    python -m experiments.grounds_reference read     [--out OUT]   (once; writes results.json)

Caller: its own command line; unwired by design (no row wires it yet). OUT must be private (gitignored). The logs
hold item ids, attempts, fixed failure phrases and parsed fields; ``comment.jsonl`` holds comment text and stays
private. Scale: 60 items, at most 360 calls over both logs, one request at a time, one log line per item.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from experiments import epistemic_critic2 as e2
from experiments import trial_provider as tp
from service import review_flag_comments as fc
from service import review_flags as rf
from service.review_calibration import Refusal, _root

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_FILE = ROOT / 'experiments' / 'grounds_reference_prompts.json'
PROMPTS_FILE_SHA256 = 'f642c9523cf759c8e8d9163c1591af3c7edca1e449095ca020d5a358a608249a'
COMMENT_SHA256 = '8bdcd150901ce7c697518b20900490c6446b01bf69e4c429d70c16b73f06ad04'
JUDGE_SHA256 = 'fa5ce4d963baafc97258584f56165b2c2da0acb51ad3fa8afbf69c96d533d141'
PRIVATE = Path('/work/embed-write/output/epistemic-critic')
OUT = PRIVATE / 'fl03-r313'
SAMPLE = PRIVATE / 'r313-2' / 'sample.jsonl'
LABELS = PRIVATE / 'r313-2' / 'labels.jsonl'
CHOSEN = PRIVATE / 'flags-r313-b' / 'chosen.json'
UNITS = Path(rf.EP43_UNITS)

SEED, PER_KIND, PER_DOC = 7309, 30, 2
KINDS = {'grounds_not_given': 1, 'grounds_given': 2}  # kind -> k of default_rng([SEED, k])
ATTEMPTS, MAX_CHARS, CAP, DRAWS, MIN_A, MIN_J, TOP, BAR = 3, 240, 360, 2000, 50, 10, 0.80, 0.60
GROUNDS = ('source', 'given', 'not given')
OPENING = 'Rests on an external source: check the reference'
COMMENTER = ('deepseek', {})
JUDGE = ('minimax', {'thinking': {'type': 'disabled'}})
READINGS = {1: 'cannot tell: too few answered', 2: 'still one message',
            3: 'cannot tell: too few sourced items in the draw', 4: 'does not see sources as the judge does',
            5: 'sorts sourced claims apart, LLM-judged'}


class BadReply(ValueError):
    """A failed attempt: the reason is a fixed phrase, never reply text."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path) -> str:
    return rf.ec.file_sha(Path(path))


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


# --- prompts, items, draw ---------------------------------------------------------------------------

def load_prompts(path=PROMPTS_FILE) -> dict:
    """Both frozen prompts; the file and each prompt must match their frozen hashes."""
    if file_sha(path) != PROMPTS_FILE_SHA256:
        raise Refusal('refused: the prompts file differs from its frozen hash')
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if _sha(data['comment_prompt']) != COMMENT_SHA256 or _sha(data['judge_prompt']) != JUDGE_SHA256:
        raise Refusal('refused: a prompt differs from its frozen hash')
    return {'comment_prompt': data['comment_prompt'], 'judge_prompt': data['judge_prompt']}


def render(template: str, passage: str) -> str:
    return template.replace('{passage}', passage, 1)


def load_items(sample, labels) -> list[dict]:
    """Sample items with the deepseek critic's stored kind (``epistemic_critic2.replies``, prompt version 2)."""
    rep = e2.replies(labels, e2._sha(e2.PROMPT))
    out = []
    for it in rf.ec.eco.read_jsonl(sample):
        parsed = rep.get((it['item'], 'deepseek', 'full'))
        out.append({'item': it['item'], 'doc': int(it['doc']), 'units': it['units'], 'at': it['at'],
                    'kind': parsed.get('label') if parsed else None})
    return out


def draw(items) -> list[dict]:
    """30 per kind: integer-sorted ids, ``default_rng([7309, k]).permutation(n)``, at most 2 per document."""
    chosen = []
    for kind, k in KINDS.items():
        pool = sorted((i for i in items if i['kind'] == kind), key=lambda i: int(i['item'][1:]))
        taken, per = [], Counter()
        for j in np.random.default_rng([SEED, k]).permutation(len(pool)):
            it = pool[int(j)]
            if per[it['doc']] < PER_DOC:
                per[it['doc']] += 1
                taken.append(it)
                if len(taken) == PER_KIND:
                    break
        if len(taken) < PER_KIND:
            raise Refusal(f'refused: only {len(taken)} items of {kind} under the per-document cap')
        chosen += taken
    out = []
    for it in sorted(chosen, key=lambda i: int(i['item'][1:])):
        passage = fc.passage_text(it['units'], it['at'], None)
        out.append({**it, 'passage': passage, 'passage_sha256': _sha(passage)})
    return out


def ep46_count(items, chosen, units) -> tuple[int, int]:
    """(document numbers the EP-46 document maps to, sample items in it). Streams the units file."""
    doc_id = json.loads(Path(chosen).read_text(encoding='utf-8'))['document']
    nums = {int(u['doc']) for u in rf.ec.eco.read_jsonl(units) if u['doc_id'] == doc_id}
    return len(nums), sum(i['doc'] in nums for i in items)


# --- freeze -----------------------------------------------------------------------------------------

def _inputs(sample, labels, chosen, prompts) -> dict:
    return {'sample': file_sha(sample), 'labels': file_sha(labels), 'chosen': file_sha(chosen),
            'prompts_file': file_sha(prompts)}


def _items_record(items) -> dict:
    ids = {i['item']: {'passage_sha256': i['passage_sha256'], 'kind': i['kind'], 'doc': i['doc']} for i in items}
    return {'items': ids, 'items_sha256': _sha(json.dumps(ids, sort_keys=True))}


def freeze(out=OUT, sample=SAMPLE, labels=LABELS, chosen=CHOSEN, units=UNITS, prompts=PROMPTS_FILE) -> dict:
    """Write ``freeze.json`` once, before the first call."""
    out = Path(out)
    _root(out, 'output directory')
    p = load_prompts(prompts)
    everything = load_items(sample, labels)
    mapped, inside = ep46_count(everything, chosen, units)
    if inside:
        raise Refusal(f'refused: {inside} sample item(s) lie in the EP-46 document')
    items = draw(everything)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise Refusal('refused: freeze.json exists; continue, never a second freeze')
    if any((out / n).exists() for n in ('comment.jsonl', 'judge.jsonl', 'results.json')):
        raise Refusal('refused: output exists without a freeze')
    record = {'row': 'FL-03', 'comment_prompt_sha256': _sha(p['comment_prompt']),
              'judge_prompt_sha256': _sha(p['judge_prompt']), 'prompts_file_sha256': file_sha(prompts),
              'commenter': {'provider': COMMENTER[0], 'model': tp.PROVIDERS[COMMENTER[0]][2], 'temperature': 0,
                            'extra_body': COMMENTER[1]},
              'judge': {'provider': JUDGE[0], 'model': tp.PROVIDERS[JUDGE[0]][2], 'temperature': 0,
                        'extra_body': JUDGE[1]},
              'seed': SEED, 'per_kind': PER_KIND, 'per_doc': PER_DOC, 'attempts': ATTEMPTS, 'max_chars': MAX_CHARS,
              'cap': CAP, 'draws': DRAWS, 'opening': OPENING, 'readings': READINGS,
              'inputs': _inputs(sample, labels, chosen, prompts), 'ep46_documents_mapped': mapped,
              'ep46_items': inside, 'critic_label_prompt_sha256': e2._sha(e2.PROMPT),
              **_items_record(items), 'module_sha256': file_sha(__file__), 'frozen_at': _now()}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_frozen(out, sample, labels, chosen, prompts):
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise Refusal('refused: no freeze.json; freeze before any call')
    frozen = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
    p = load_prompts(prompts)
    if (frozen['comment_prompt_sha256'], frozen['judge_prompt_sha256']) != (_sha(p['comment_prompt']),
                                                                             _sha(p['judge_prompt'])):
        raise Refusal('refused: a prompt differs from freeze.json')
    if frozen['module_sha256'] != file_sha(__file__):
        raise Refusal('refused: the module differs from freeze.json')
    if frozen['inputs'] != _inputs(sample, labels, chosen, prompts):
        raise Refusal('refused: an input differs from freeze.json')
    items = draw(load_items(sample, labels))
    if _items_record(items)['items_sha256'] != frozen['items_sha256']:
        raise Refusal('refused: the items differ from freeze.json')
    return frozen, p, items


# --- replies ----------------------------------------------------------------------------------------

def _json(text: str):
    body = text.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', body, re.S)
    if fence:
        body = fence.group(1)
    try:
        return json.loads(body)
    except ValueError:
        raise BadReply('not json') from None


def parse_comment(text: str) -> tuple[str, str]:
    got = _json(text)
    if not isinstance(got, dict) or not isinstance(got.get('comment'), str) or got.get('grounds') not in GROUNDS:
        raise BadReply('wrong shape')
    comment = ' '.join(got['comment'].split())
    if not comment:
        raise BadReply('empty')
    if len(comment) > MAX_CHARS:
        raise BadReply('over length')
    if fc.sentences(comment) != 1:
        raise BadReply('more than one sentence')
    if got['grounds'] == 'source' and not comment.startswith(OPENING):
        raise BadReply('no opening')
    return comment, got['grounds']


def parse_judge(text: str) -> bool:
    got = _json(text)
    if not isinstance(got, dict) or not isinstance(got.get('source'), bool):
        raise BadReply('wrong shape')
    return got['source']


# --- passes -----------------------------------------------------------------------------------------

def read_log(path) -> list[dict]:
    return list(rf.ec._log(path))


def calls_of(log) -> int:
    return sum(r.get('attempts', 0) for r in log)


def _pass(out, name, template_key, parse, fields, model, sample, labels, chosen, prompts, cap) -> dict:
    """One pass: one answered call per item without an entry; every attempt counts towards ``cap`` over both
    logs; a reached cap ends the pass (returned, not raised); a provider error stops with nothing for the item."""
    out = Path(out)
    frozen, p, items = check_frozen(out, sample, labels, chosen, prompts)
    path, other = out / f'{name}.jsonl', out / ('judge.jsonl' if name == 'comment' else 'comment.jsonl')
    done = {r['id'] for r in read_log(path) if r['event'] in (name, 'failed')}
    calls = calls_of(read_log(path)) + calls_of(read_log(other))
    prompt_sha = frozen[f'{template_key}_sha256']
    cap_reached = False
    with path.open('a', encoding='utf-8') as fh:
        def write(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

        write({'event': 'started', 'at': _now(), 'attempts': 0})
        for item in items:
            if item['item'] in done or cap_reached:
                continue
            failures = []
            for attempt in range(1, ATTEMPTS + 1):
                if calls >= cap:
                    write({'event': 'stopped', 'reason': 'cap', 'id': item['item'], 'attempts': attempt - 1,
                           'failures': failures})
                    cap_reached = True
                    break
                calls += 1
                try:
                    reply = model(render(p[template_key], item['passage']), temperature=0)
                except tp.TrialProviderError:
                    meta = getattr(model, 'last_failure_meta', None) or {}
                    write({'event': 'stopped', 'reason': 'provider error', 'id': item['item'], 'attempts': attempt,
                           'failures': failures, 'kind': meta.get('kind'), 'http_status': meta.get('http_status'),
                           'at': _now()})
                    raise Refusal(f'stopped: provider error ({meta.get("kind")}, HTTP {meta.get("http_status")}); '
                                  f'nothing written for the item; run {name} again') from None
                try:
                    got = parse(reply)
                except BadReply as exc:
                    failures.append(str(exc))
                    continue
                write({'event': name, 'id': item['item'], 'item_sha256': item['passage_sha256'],
                       'prompt_sha256': prompt_sha, 'model': getattr(model, 'model_id', None), **fields(got),
                       'attempts': attempt, 'failures': failures})
                break
            else:
                write({'event': 'failed', 'id': item['item'], 'item_sha256': item['passage_sha256'],
                       'attempts': ATTEMPTS, 'failures': failures})
        write({'event': 'ended', 'at': _now(), 'attempts': 0, 'cap_reached': cap_reached})
    log = read_log(path)
    return {'pass': name, 'answered': sum(r['event'] == name for r in log),
            'failed': sum(r['event'] == 'failed' for r in log), 'calls': calls_of(log),
            'calls_both_logs': calls_of(log) + calls_of(read_log(other)), 'cap_reached': cap_reached}


def comment(out=OUT, sample=SAMPLE, labels=LABELS, chosen=CHOSEN, units=UNITS, prompts=PROMPTS_FILE, model=None,
            cap=CAP) -> dict:
    model = model or tp.cloud_model(COMMENTER[0], extra_body=COMMENTER[1] or None)
    return _pass(out, 'comment', 'comment_prompt', parse_comment,
                 lambda g: {'comment': g[0], 'grounds': g[1]}, model, sample, labels, chosen, prompts, cap)


def judge(out=OUT, sample=SAMPLE, labels=LABELS, chosen=CHOSEN, units=UNITS, prompts=PROMPTS_FILE, model=None,
          cap=CAP) -> dict:
    model = model or tp.cloud_model(JUDGE[0], extra_body=JUDGE[1])
    return _pass(out, 'judge', 'judge_prompt', parse_judge, lambda s: {'source': s}, model, sample, labels, chosen,
                 prompts, cap)


# --- reading ----------------------------------------------------------------------------------------

def doc_interval(docs, nums, dens, draws=DRAWS, seed=SEED) -> dict:
    """Ratio sum(num)/sum(den) over 2,000 resamples of documents (sorted order); empty denominators left out."""
    nums, dens = np.asarray(nums, float), np.asarray(dens, float)
    rows = np.random.default_rng(seed).integers(0, len(docs), size=(draws, len(docs)))
    vals, left = [], 0
    for row in rows:
        den = dens[row].sum()
        if den == 0:
            left += 1
        else:
            vals.append(nums[row].sum() / den)
    interval = [float(x) for x in np.quantile(vals, [0.025, 0.975])] if vals else None
    return {'interval': interval, 'left_out': left, 'draws': draws}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1 else (po - pe) / (1 - pe)


def figures(items, comments, judges, draws=DRAWS) -> dict:
    """The row's reading in order, from unrounded figures, and the beside figures (deciding nothing)."""
    a = [i for i in items if i['item'] in comments and i['item'] in judges]
    J = {i['item'] for i in a if judges[i['item']]['source']}
    C = {i['item'] for i in a if comments[i['item']]['grounds'] == 'source'}
    JC = J & C
    counts = Counter(comments[i['item']]['grounds'] for i in a)
    top = max(counts.values()) / len(a) if a else 0.0
    j_in_c = len(JC) / len(J) if J else None
    c_in_j = len(JC) / len(C) if C else None
    if len(a) < MIN_A:
        reading = 1
    elif top >= TOP:
        reading = 2
    elif len(J) < MIN_J:
        reading = 3
    elif not C or j_in_c < BAR or c_in_j < BAR:
        reading = 4
    else:
        reading = 5
    docs = sorted({i['doc'] for i in a})
    per = {d: [0, 0, 0] for d in docs}  # |J∩C|, |J|, |C|
    for i in a:
        per[i['doc']][0] += i['item'] in JC
        per[i['doc']][1] += i['item'] in J
        per[i['doc']][2] += i['item'] in C
    col = lambda k: [per[d][k] for d in docs]  # noqa: E731
    table = {g: {k: sum(1 for i in a if comments[i['item']]['grounds'] == g and i['kind'] == k) for k in KINDS}
             for g in GROUNDS}
    by_kind = {k: [i for i in a if i['kind'] == k] for k in KINDS}
    lengths = sorted(len(c['comment']) for c in comments.values())
    return {'reading_number': reading, 'reading': READINGS[reading], 'items': len(items), 'A': len(a),
            'J': len(J), 'C': len(C), 'J_and_C': len(JC), 'grounds_counts': {g: counts.get(g, 0) for g in GROUNDS},
            'top_share': top, 'share_of_J_in_C': j_in_c, 'share_of_C_in_J': c_in_j,
            'documents': len(docs),
            'share_of_J_in_C_ci': doc_interval(docs, col(0), col(1), draws) if docs else None,
            'share_of_C_in_J_ci': doc_interval(docs, col(0), col(2), draws) if docs else None,
            'kappa': kappa([i['item'] in C for i in a], [i['item'] in J for i in a]) if a else None,
            'grounds_by_kind': table,
            'judge_source_share_by_kind': {k: (sum(i['item'] in J for i in v) / len(v) if v else None)
                                           for k, v in by_kind.items()},
            'answered_by_kind': {k: len(v) for k, v in by_kind.items()},
            'comment_length': {'min': lengths[0], 'median': float(np.median(lengths)), 'max': lengths[-1]}
            if lengths else None}


def _model_stats(log, name) -> dict:
    return {'calls': calls_of(log), 'answered': sum(r['event'] == name for r in log),
            'retries': sum(r.get('attempts', 0) - 1 for r in log if r['event'] in (name, 'failed')),
            'failed_items': sum(r['event'] == 'failed' for r in log),
            'stops': {k: sum(r['event'] == 'stopped' and r.get('reason') == k for r in log)
                      for k in ('provider error', 'cap')},
            'failure_phrases': dict(Counter(f for r in log for f in r.get('failures', []))),
            'passes': [(r['at'], r['event']) for r in log if r['event'] in ('started', 'ended')]}


def read(out=OUT, sample=SAMPLE, labels=LABELS, chosen=CHOSEN, units=UNITS, prompts=PROMPTS_FILE) -> dict:
    """Once: the reading from both logs into ``results.json``. Refuses while a pass is unfinished."""
    out = Path(out)
    started = _now()
    frozen, _, items = check_frozen(out, sample, labels, chosen, prompts)
    if (out / 'results.json').exists():
        raise Refusal('refused: results.json exists; one read')
    logs = {n: read_log(out / f'{n}.jsonl') for n in ('comment', 'judge')}
    capped = any(r['event'] == 'stopped' and r.get('reason') == 'cap' for log in logs.values() for r in log)
    for n, log in logs.items():
        ended = {r['id'] for r in log if r['event'] in (n, 'failed')}
        if not capped and any(i['item'] not in ended for i in items):
            raise Refusal(f'refused: the {n} pass is unfinished; run {n} again')
    comments = {r['id']: r for r in logs['comment'] if r['event'] == 'comment'}
    judges = {r['id']: r for r in logs['judge'] if r['event'] == 'judge'}
    result = {'row': 'FL-03', **figures(items, comments, judges),
              'per_model': {'commenter': _model_stats(logs['comment'], 'comment'),
                            'judge': _model_stats(logs['judge'], 'judge')},
              'calls_total': calls_of(logs['comment']) + calls_of(logs['judge']), 'cap_reached': capped,
              'freeze_sha256': file_sha(out / 'freeze.json'), 'comment_sha256': file_sha(out / 'comment.jsonl'),
              'judge_sha256': file_sha(out / 'judge.jsonl'), 'module_sha256_at_freeze': frozen['module_sha256'],
              'frozen_at': frozen['frozen_at'], 'read_started': started, 'read_at': _now()}
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def _public(result) -> dict:
    """Counts and figures only for the terminal (the per-model pass times and phrases stay in results.json)."""
    return {k: v for k, v in result.items() if k != 'per_model'} | {
        'per_model': {m: {k: v for k, v in s.items() if k != 'passes'} for m, s in result['per_model'].items()}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'comment', 'judge', 'read'):
        q = sub.add_parser(name)
        q.add_argument('--out', default=str(OUT))
    a = p.parse_args(argv)
    try:
        if a.cmd == 'freeze':
            got = freeze(a.out)
            print('frozen', got['frozen_at'], 'sha256', file_sha(Path(a.out) / 'freeze.json'), 'module',
                  got['module_sha256'], 'items', len(got['items']), 'items_sha256', got['items_sha256'],
                  'ep46_items', got['ep46_items'])
        elif a.cmd in ('comment', 'judge'):
            print(json.dumps({'started': _now(), **(comment if a.cmd == 'comment' else judge)(a.out),
                              'ended': _now()}))
        else:
            print(json.dumps(_public(read(a.out))))
    except (Refusal, tp.TrialProviderError) as exc:
        p.exit(2, f'grounds_reference refused: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
