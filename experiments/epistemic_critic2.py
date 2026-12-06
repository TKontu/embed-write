"""EP-43: the critic as the signal for a claim without grounds; second attempt at two-critic agreement.

LLM-built throughout: both critics are LLMs (D-019 trial models); no expert reads any label.

Part A: a rubric prompt, version 2, that answers in steps (is the marked unit a claim that needs grounds; which
units in reach give them, by index, or "self"); the label {not_a_claim, grounds_given, grounds_not_given} is
derived by code from that structured reply. Developed on the pilot's 400 items only (``develop``), then frozen,
then one run on a fresh seeded sample of 400 units (seed 7306, the pilot's population rules, the pilot's 400
excluded, at most 20 per document). Part B: where a critic names neighbour units as the grounds, it is asked again
with those units removed, and with as many other neighbour units removed as the control. Callers, in order::

    python -m experiments.epistemic_critic2 smoke   --out OUT
    python -m experiments.epistemic_critic2 develop --out OUT --pilot PILOT --draft NAME
    python -m experiments.epistemic_critic2 sample  --out OUT --pilot PILOT --anchor DIR --support DIR \\
        --converted DIR --pairs DIR --pair-vectors DIR
    python -m experiments.epistemic_critic2 freeze  --out OUT
    python -m experiments.epistemic_critic2 label   --out OUT     (resumable; never a second freeze)
    python -m experiments.epistemic_critic2 intervene --out OUT   (part B; resumable)
    python -m experiments.epistemic_critic2 report  --out OUT     (resumable: long fits kept in fits.json)

Unwired by design: called by its own command line; row EP-43. Experiment code, no flag. OUT must be gitignored.
Memory: the frame is streamed; stored vectors are memory-mapped and only sampled rows are read.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import threading
import time

import numpy as np

from experiments import epistemic_anchor as ea
from experiments import epistemic_corpus as eco
from experiments import epistemic_critic as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_stats as es
from experiments import epistemic_support as esu
from experiments import trial_provider as tp

SEED, SIZE, SHARE, NEAR = 7306, 400, 0.05, 3
DRAWS = 1000
LABELS = ec.LABELS
MODELS = ec.MODELS
ATTEMPTS, WORKERS = 3, 4
CAP_TOTAL, CAP_DEVELOP, CAP_LABEL, CAP_INTERVENE = 2200, 600, 1000, 600
B_ITEMS = 150  # per critic
B_MIN = 30
DEV_SEED, DEV_ITEMS = 7306, 100
CONDITIONS = ('full', 'named_removed', 'control_removed')
PROMPT_VERSION = 2

_RUBRIC = '''You read numbered sentences from a document. Sentence [{at}] is marked with >>> and <<<.
Answer about the marked sentence only, in two steps.

Step 1. Does the marked sentence make a claim that needs grounds?
Yes: it states as true something a careful reader could doubt or ask "how do you know?" about: a finding, a result, a judgement or evaluation, a generalisation, a cause or effect, a comparison, a prediction, or a recommendation presented as warranted.
No: a heading, label or fragment; a question; an instruction or procedure step; a definition of a term; what the document or section will do; a plain report of what was done (a method step) with no finding; a reference entry; or a fact so basic that no reader of this kind of document would doubt it.

Step 2. Only if yes: which sentences give grounds for this claim?
Grounds are any of: an observation; a measurement, figure or data; a cited source (a reference or note mark, a named source, or a pointer to a table or figure that holds the data); or stated reasoning that supports the claim.
- Give the number of each other sentence that gives grounds for this particular claim. A sentence on the same topic that does not support it does not count, nor does one that only repeats the claim.
- Give "self" if the marked sentence carries its own grounds (it states the figure or observation, cites or names a source or note, or gives a reason for itself).
- Give an empty list if the passage gives no grounds.
Judge only what is written, not whether the claim is true.

Reply with one JSON object and nothing else, for example {{"claim": true, "grounds": [2, "self"]}} or {{"claim": true, "grounds": []}} or {{"claim": false, "grounds": []}}.

Sentences:
{passage}'''

# Drafts tried in development on pilot items only (none holds corpus text); the frozen prompt is FINAL.
_TIGHT = (_RUBRIC
          .replace('- Give the number of each other sentence that gives grounds for this particular claim. A sentence '
                   'on the same topic that does not support it does not count, nor does one that only repeats the '
                   'claim.',
                   '- Give the number of each other sentence that gives grounds for this particular claim: it states '
                   'the observation, figure, source or reason the claim rests on. Background, context, the topic '
                   'being introduced, a parallel or further claim, or a sentence that only repeats the claim does '
                   'not count.')
          .replace('Judge only what is written, not whether the claim is true.',
                   'Judge only what is written, not whether the claim is true. Decide briefly; do not write out '
                   'your steps.'))
DRAFTS = {'v2a': _RUBRIC, 'v2b': _TIGHT}
FINAL = 'v2b'
PROMPT = DRAFTS[FINAL]

EXPECTED = {
    'kappa': 0.55, 'reading_a': 'NOT YET',
    'reason': 'Development on 100 pilot items weighted to the two large disagreement cells (55 of 100) gave tuned '
              'kappa 0.45 to 0.51 with v2a and v2b on the same 75 items, against 0.15 for the pilot prompt on them. '
              'A fresh sample is not weighted to disagreements, so kappa should be higher than on the development '
              'set, but tuning flatters and MiniMax-M3 still names grounds more readily than deepseek-v4-flash; '
              'about 0.55, interval low end under 0.50.'}

RULE_A = ('Rule A (fixed by the planner, delegated D-031; a proposal the operator may overturn): on the three labels '
          'over all 400 items, document-bootstrap 95 % interval as in the pilot. AGREES: kappa at least 0.60 and the '
          "interval's low end at least 0.50. NOT YET: kappa from 0.40 up to 0.60, or 0.60 and above with the low end "
          'under 0.50. DOES NOT AGREE: kappa under 0.40. Also report raw agreement, the confusion table, each '
          "critic's label counts, and kappa on the two-way question (grounds not given against the rest).")
RULE_B = ('Rule B: DEPENDS ON ITS GROUNDS for a critic if at least 30 items are tested, the share that changes to '
          '"grounds not given" with the named units removed is at least 0.60, and it is at least 0.30 above the '
          'share under the control. FAILS if the share is under 0.40 or the difference is under 0.15. Otherwise NOT '
          'DECIDED. Per critic; report both shares with intervals, the number left out and the share of "self"-only '
          'answers.')
PART_B = ('For every fresh-sample item where a critic says grounds given and names at least one neighbour unit (not '
          'only "self"), ask the same critic twice more: once with the named units removed from the passage, once '
          'with the same number of other neighbour units removed (seeded choice, the marked unit never removed; if '
          'there are not enough other units, the item is left out and counted). If a critic has more than 150 such '
          'items, take a seeded 150. Remaining sentences are renumbered from 0.')
SECONDARY = ('The pilot\'s EP-23 reading (epistemic_critic.ep23, ceiling first, then general, frame and the two word '
             'lists) on the items both critics label the same claim with the same verdict, with the pilot\'s frozen '
             'plan (epistemic_critic.plan) unchanged. Reported beside; decides nothing.')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- prompt, reply, label ---------------------------------------------------------------------------

def numbered(units, at: int) -> str:
    return '\n'.join(f'[{i}] >>> {t} <<<' if i == at else f'[{i}] {t}' for i, t in enumerate(units))


def render(units, at: int, prompt: str = PROMPT) -> str:
    return prompt.format(at=at, passage=numbered(units, at))


def split_passage(text: str):
    """Units and marked index of a pilot passage (one unit per line, the claim between >>> and <<<)."""
    units, at = [], None
    for i, line in enumerate(text.split('\n')):
        if line.startswith('>>> ') and line.endswith(' <<<'):
            at, line = i, line[4:-4]
        units.append(line)
    if at is None:
        raise ValueError('no marked unit')
    return units, at


_OBJ = re.compile(r'\{[^{}]*\}')


def parse(reply: str, n: int, at: int):
    """{'claim', 'grounds', 'label'} from a reply, or None. Only "claim" and "grounds" are read.

    Grounds: indexes in range (the marked index becomes "self") and "self"; others are dropped."""
    for raw in reversed(_OBJ.findall(reply or '')):
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict) or 'claim' not in obj:
            continue
        c = obj['claim']
        if isinstance(c, str):
            c = {'true': True, 'yes': True, 'false': False, 'no': False}.get(c.strip().lower())
        if not isinstance(c, bool):
            return None
        grounds = obj.get('grounds') or []
        if not isinstance(grounds, list):
            grounds = [grounds]
        got = set()
        for g in grounds:
            if isinstance(g, str) and g.strip().lower() == 'self':
                got.add('self')
                continue
            if isinstance(g, str) and g.strip().strip('[]').isdigit():
                g = int(g.strip().strip('[]'))
            if isinstance(g, int) and not isinstance(g, bool) and 0 <= g < n:
                got.add('self' if g == at else g)
        grounds = sorted(x for x in got if x != 'self') + (['self'] if 'self' in got else [])
        return {'claim': c, 'grounds': grounds if c else [], 'label': derive(c, grounds)}
    return None


def derive(claim: bool, grounds) -> str:
    if not claim:
        return 'not_a_claim'
    return 'grounds_given' if grounds else 'grounds_not_given'


def named_neighbours(grounds) -> list[int]:
    return [g for g in grounds if g != 'self']


# --- calls ------------------------------------------------------------------------------------------

def _log(path):
    return ec._log(path)


def sent_calls(path) -> int:
    return sum(1 for r in _log(path) if r.get('event') == 'sent')


def replies(path, prompt_hash) -> dict:
    """(item, provider, condition) -> parsed reply or None (unparsed), for this prompt."""
    return {(r['item'], r['provider'], r.get('condition', 'full')): r['parsed'] for r in _log(path)
            if r.get('event') == 'reply' and r.get('prompt_sha256') == prompt_hash}


def run_calls(jobs, models, log_path, prompt_hash, max_calls, prior_calls=0, attempts=ATTEMPTS, workers=1) -> dict:
    """One answered call per job; append-only log; every attempt counts towards ``max_calls``.

    A job: {'item', 'provider', 'condition', 'units', 'at'}. A ``sent`` line precedes each call."""
    done = replies(log_path, prompt_hash)
    state = {'calls': prior_calls + sent_calls(log_path), 'new': 0, 'failed': 0, 'cap': False}
    lock = threading.Lock()
    fh = open(log_path, 'a', encoding='utf-8')

    def write(rec):
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fh.flush()

    def one(job):
        model = models[job['provider']]
        key = {'item': job['item'], 'provider': job['provider'], 'condition': job['condition']}
        for attempt in range(1, attempts + 1):
            with lock:
                if state['calls'] >= max_calls:
                    state['cap'] = True
                    return
                state['calls'] += 1
                state['new'] += 1
                write({'event': 'sent', **key, 'attempt': attempt, 'prompt_sha256': prompt_hash})
            t = time.time()
            try:
                reply = model(render(job['units'], job['at'], job.get('prompt', PROMPT)), temperature=0)
            except tp.TrialProviderError as exc:
                with lock:
                    write({'event': 'error', **key, 'attempt': attempt, 'error': str(exc),
                           'prompt_sha256': prompt_hash})
                if not exc.retryable:
                    break
                time.sleep(0 if workers == 1 else 2 * attempt)
                continue
            with lock:
                write({'event': 'reply', **key, 'model': model.model_id, 'attempt': attempt,
                       'parsed': parse(reply, len(job['units']), job['at']), 'reply': reply,
                       'seconds': round(time.time() - t, 2), 'meta': getattr(model, 'last_reply_meta', None),
                       'prompt_sha256': prompt_hash})
            return
        with lock:
            state['failed'] += 1

    todo = [j for j in jobs if (j['item'], j['provider'], j['condition']) not in done]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, todo))
    finally:
        fh.close()
    return {'calls': state['calls'], 'new_calls': state['new'], 'failed': state['failed'],
            'stopped_at_cap': state['cap'], 'answered': len(replies(log_path, prompt_hash))}


def _models():
    return {p: tp.cloud_model(p) for p in MODELS}


def calls_before(out) -> dict:
    """Calls made in this row before the freeze: smoke and development."""
    out = Path(out)
    return {'smoke': sent_calls(out / 'smoke.jsonl'), 'develop': sent_calls(out / 'develop.jsonl')}


# --- smoke and development --------------------------------------------------------------------------

SMOKE_UNITS = ['The new pump was installed in the north building in March.',
               'Its energy use fell by a fifth over the following six months, according to the meter logs.',
               'The new pump is therefore more efficient than the old one.',
               'Section 4 describes the costs.']


def smoke(out, models=None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{'item': 'synthetic', 'provider': p, 'condition': 'full', 'units': SMOKE_UNITS, 'at': 2}
            for p in MODELS]
    run_calls(jobs, models or _models(), out / 'smoke.jsonl', _sha(PROMPT), max_calls=4, attempts=2)
    return {p: v for (i, p, c), v in replies(out / 'smoke.jsonl', _sha(PROMPT)).items()}


def pilot_items(pilot) -> list[dict]:
    items = []
    for r in eco.read_jsonl(Path(pilot) / 'sample.jsonl'):
        units, at = split_passage(r['passage'])
        items.append({'item': r['item'], 'row': r['row'], 'doc': r['doc'], 'units': units, 'at': at})
    return items


def pilot_labels(pilot) -> dict:
    frozen = json.loads((Path(pilot) / 'freeze.json').read_text())
    return ec.read_labels(Path(pilot) / 'labels.jsonl', frozen['prompt_sha256'])


def dev_set(items, labels, seed=DEV_SEED, size=DEV_ITEMS) -> list[dict]:
    """Seeded development subset: 40 % from the (given, not given) cell, 15 % from (not a claim, not given), the
    rest from all other items, by the pilot's labels (minimax first)."""
    a, b = MODELS
    cell = lambda it: (labels.get((it['item'], a)), labels.get((it['item'], b)))
    big = [it for it in items if cell(it) == ('grounds_given', 'grounds_not_given')]
    small = [it for it in items if cell(it) == ('not_a_claim', 'grounds_not_given')]
    rest = [it for it in items if it not in big and it not in small]
    rng = np.random.default_rng(seed)
    pick = lambda xs, k: [xs[i] for i in sorted(rng.permutation(len(xs))[:k])]
    k1, k2 = int(0.40 * size), int(0.15 * size)
    return pick(big, k1) + pick(small, k2) + pick(rest, size - k1 - k2)


def develop(out, pilot, draft, models=None, workers=WORKERS) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: frozen; development is over')
    prompt = DRAFTS[draft]
    items = dev_set(pilot_items(pilot), pilot_labels(pilot))
    jobs = [{'item': it['item'], 'provider': p, 'condition': 'full', 'units': it['units'], 'at': it['at'],
             'prompt': prompt} for it in items for p in MODELS]
    prior = calls_before(out)['smoke']
    ran = run_calls(jobs, models or _models(), out / 'develop.jsonl', _sha(prompt), CAP_DEVELOP, prior,
                    workers=workers)
    return ran | {'reading': dev_reading(out, pilot, draft)}


def dev_reading(out, pilot, draft) -> dict:
    items = dev_set(pilot_items(pilot), pilot_labels(pilot))
    got = replies(Path(out) / 'develop.jsonl', _sha(DRAFTS[draft]))
    old = pilot_labels(pilot)
    a, b = MODELS
    lab = lambda p, it: (got.get((it['item'], p, 'full')) or {}).get('label')
    both = [it for it in items if lab(a, it) in LABELS and lab(b, it) in LABELS]
    new = ec.agreement([lab(a, it) for it in both], [lab(b, it) for it in both], [it['doc'] for it in both])
    was = ec.agreement([old[(it['item'], a)] for it in both], [old[(it['item'], b)] for it in both],
                       [it['doc'] for it in both])
    return {'draft': draft, 'items': len(items), 'both_answered': len(both), 'tuned_not_a_result': True,
            'v2': {k: new[k] for k in ('raw', 'kappa', 'kappa_ci', 'table')},
            'pilot_v1_same_items': {k: was[k] for k in ('raw', 'kappa', 'table')}}


# --- sample -----------------------------------------------------------------------------------------

def sample(out, pilot, anchor, support, converted, pairs, pair_vectors) -> dict:
    """Fresh seeded sample by the pilot's population rules, the pilot's units excluded. No call is made."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the sample is fixed')
    pilot_rows = {r['row'] for r in eco.read_jsonl(Path(pilot) / 'sample.jsonl')}
    frozen = json.loads((Path(anchor) / 'freeze.json').read_text())
    inner, dropped = frozen['paths'], frozen['read']['dropped']
    rows = ea.load(inner, dropped)
    at, _, _ = ec._stores(anchor, support, inner, rows, converted, dropped)
    eligible, where = [], {}
    for i, u in enumerate(eco.read_jsonl(inner['units'])):
        if rows['keep'][i] and rows['label'][i] != ea.EXCLUDED:
            hit = at.get(esu._digest(ea.mask(u['text'])[0]))
            if hit:
                eligible.append(i)
                where[i] = hit
    population = len(eligible)
    eligible = np.array([i for i in eligible if i not in pilot_rows])
    chosen = ec.draw(eligible, rows['doc'][eligible], SIZE, SHARE, SEED)
    want = {r for c in chosen for r in range(c - NEAR, c + NEAR + 1)}
    place, text, masked = {}, {}, {}
    for i, r in enumerate(eco.read_jsonl(inner['frame'])):
        if i in want:
            place[i], text[i] = (r['doc_id'], (r.get('context') or {}).get('heading')), r['text']
    keep = set(chosen.tolist())
    for i, u in enumerate(eco.read_jsonl(inner['units'])):
        if i in keep:
            masked[i] = ea.mask(u['text'])[0]
    dirs = ea.directions({'pairs': pairs, 'pair_vectors': str(Path(pair_vectors) / 'pair-vectors.npy'),
                          'pair_index': str(Path(pair_vectors) / 'pair-vectors.json')})
    if missing := [d for k, d in ec.ROWS.values() if k == 'direction' and d not in dirs]:
        raise SystemExit(f'refused: no direction for {missing}')
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for c in chosen.tolist():
            near = ec.neighbourhood(c, place, NEAR)
            fh.write(json.dumps({'item': f'u{c}', 'row': c, 'doc': int(rows['doc'][c]), 'store': list(where[c]),
                                 'masked': masked[c], 'units': [text[r] for r in near], 'at': near.index(c)},
                                ensure_ascii=False) + '\n')
    record = {'sample_sha256': ec.file_sha(out / 'sample.jsonl'), 'seed': SEED, 'size': SIZE, 'share': SHARE,
              'near': NEAR, 'population': population, 'pilot_excluded': len(pilot_rows),
              'population_after_exclusion': int(len(eligible)),
              'population_documents': int(len(np.unique(rows['doc'][eligible]))),
              'documents': int(len(np.unique(rows['doc'][chosen]))),
              'largest_per_document': int(np.bincount(rows['doc'][chosen]).max()),
              'from_store': {s: sum(where[c][0] == s for c in chosen.tolist()) for s in ('anchor', 'reach')},
              'paths': {'pilot': str(Path(pilot).resolve()), 'anchor': str(Path(anchor).resolve()),
                        'support': str(Path(support).resolve()), 'converted': str(Path(converted).resolve()),
                        'pairs': str(Path(pairs).resolve()), 'pair_vectors': str(Path(pair_vectors).resolve())},
              'inputs': {'pilot/sample.jsonl': ec.file_sha(Path(pilot) / 'sample.jsonl'),
                         'frame': ec.file_sha(inner['frame']), 'units': ec.file_sha(inner['units']),
                         'anchor/masked-vectors.npy': ec.file_sha(Path(anchor) / 'masked-vectors.npy'),
                         'support/reach-vectors.npy': ec.file_sha(Path(support) / 'reach-vectors.npy'),
                         'pair-vectors.npy': ec.file_sha(Path(pair_vectors) / 'pair-vectors.npy'),
                         **{f'pairs/{p.name}': ec.file_sha(p) for p in sorted(Path(pairs).glob('*.jsonl'))}}}
    (out / 'sample.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


# --- freeze -----------------------------------------------------------------------------------------

def freeze(out) -> dict:
    """Write ``freeze.json`` once, before any label of the fresh sample."""
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume, never a second freeze')
    if (out / 'labels.jsonl').exists():
        raise SystemExit('refused: labels exist without a freeze')
    meta = json.loads((out / 'sample.json').read_text())
    if ec.file_sha(out / 'sample.jsonl') != meta['sample_sha256']:
        raise SystemExit('refused: sample.jsonl differs from sample.json')
    prior = calls_before(out)
    record = {'sample_sha256': meta['sample_sha256'], 'sample': {k: v for k, v in meta.items() if k != 'sample_sha256'},
              'prompt': PROMPT, 'prompt_version': PROMPT_VERSION, 'prompt_draft': FINAL,
              'prompt_sha256': _sha(PROMPT), 'models': {p: tp.PROVIDERS[p][2] for p in MODELS}, 'temperature': 0,
              'labels': list(LABELS), 'derivation': 'claim false -> not_a_claim; claim true and at least one valid '
              'grounds entry (index in range or "self") -> grounds_given; claim true and none -> grounds_not_given; '
              'no parsable JSON object with a boolean "claim" -> unparsed. Nothing else in the reply is read.',
              'caps': {'total': CAP_TOTAL, 'develop_and_smoke': CAP_DEVELOP, 'label': CAP_LABEL,
                       'intervene': CAP_INTERVENE, 'attempts_per_call': ATTEMPTS},
              'prior_calls': prior, 'rule_a': RULE_A, 'rule_b': RULE_B, 'part_b': PART_B,
              'part_b_items_per_critic': B_ITEMS, 'secondary': SECONDARY, 'ep23_plan': ec.plan(),
              'expected': EXPECTED, 'seed': SEED, 'draws': DRAWS,
              'code_sha256': ec.file_sha(Path(__file__)), 'pilot_code_sha256': ec.file_sha(Path(ec.__file__)),
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def check_frozen(out) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json; freeze before any label')
    frozen = json.loads((out / 'freeze.json').read_text())
    if ec.file_sha(out / 'sample.jsonl') != frozen['sample_sha256'] or frozen['prompt_sha256'] != _sha(PROMPT):
        raise SystemExit('refused: the sample or the prompt differs from freeze.json')
    return frozen


def _items(out):
    return list(eco.read_jsonl(Path(out) / 'sample.jsonl'))


def _prior_total(frozen) -> int:
    return sum(frozen['prior_calls'].values())


def label(out, models=None, workers=WORKERS) -> dict:
    out = Path(out)
    frozen = check_frozen(out)
    jobs = [{'item': it['item'], 'provider': p, 'condition': 'full', 'units': it['units'], 'at': it['at']}
            for it in _items(out) for p in MODELS]
    cap = min(CAP_LABEL, CAP_TOTAL - _prior_total(frozen))
    return run_calls(jobs, models or _models(), out / 'labels.jsonl', frozen['prompt_sha256'], cap, 0,
                     frozen['caps']['attempts_per_call'], workers)


# --- part B -----------------------------------------------------------------------------------------

def remove(units, at, drop):
    """Units without ``drop`` (indexes), and the marked unit's new index."""
    drop = set(drop)
    if at in drop:
        raise ValueError('the marked unit is never removed')
    kept = [i for i in range(len(units)) if i not in drop]
    return [units[i] for i in kept], kept.index(at)


def b_plan(items, labels, seed=SEED, limit=B_ITEMS) -> dict:
    """Per critic: the items tested in part B with their two reduced passages, and the counts around them."""
    plan = {}
    for k, p in enumerate(MODELS):
        given, self_only, left_out, testable = 0, 0, [], []
        for it in items:
            got = labels.get((it['item'], p, 'full'))
            if not got or got['label'] != 'grounds_given':
                continue
            given += 1
            named = named_neighbours(got['grounds'])
            if not named:
                self_only += 1
                continue
            others = [i for i in range(len(it['units'])) if i != it['at'] and i not in named]
            if len(others) < len(named):
                left_out.append(it['item'])
                continue
            rng = np.random.default_rng([seed, int(it['row']), k])
            control = sorted(int(x) for x in rng.choice(others, size=len(named), replace=False))
            testable.append((it, named, control))
        chosen = testable
        if len(testable) > limit:
            pick = np.random.default_rng([seed, k]).permutation(len(testable))[:limit]
            chosen = [testable[i] for i in sorted(pick)]
        plan[p] = {'grounds_given': given, 'self_only': self_only, 'left_out': len(left_out),
                   'named': len(testable), 'tested': [(it['item'], named, control) for it, named, control in chosen],
                   'jobs': [j for it, named, control in chosen for j in (
                       dict(zip(('units', 'at'), remove(it['units'], it['at'], named)), item=it['item'], provider=p,
                            condition='named_removed'),
                       dict(zip(('units', 'at'), remove(it['units'], it['at'], control)), item=it['item'], provider=p,
                            condition='control_removed'))]}
    return plan


def intervene(out, models=None, workers=WORKERS) -> dict:
    out = Path(out)
    frozen = check_frozen(out)
    labels = replies(out / 'labels.jsonl', frozen['prompt_sha256'])
    plan = b_plan(_items(out), labels)
    jobs = [j for p in MODELS for j in plan[p]['jobs']]
    cap = min(CAP_INTERVENE, CAP_TOTAL - _prior_total(frozen) - sent_calls(out / 'labels.jsonl'))
    ran = run_calls(jobs, models or _models(), out / 'intervene.jsonl', frozen['prompt_sha256'], cap, 0,
                    frozen['caps']['attempts_per_call'], workers)
    return ran | {p: {k: v for k, v in plan[p].items() if k not in ('jobs', 'tested')} for p in MODELS}


# --- readings ---------------------------------------------------------------------------------------

def reading_a(kappa: float, low: float) -> str:
    if kappa < 0.40:
        return 'DOES NOT AGREE'
    if kappa >= 0.60 and low >= 0.50:
        return 'AGREES'
    return 'NOT YET'


def reading_b(tested: int, named: float, control: float) -> str:
    if tested >= B_MIN and named >= 0.60 and named - control >= 0.30:
        return 'DEPENDS ON ITS GROUNDS'
    if named < 0.40 or named - control < 0.15:
        return 'FAILS'
    return 'NOT DECIDED'


def two_way(labels):
    return ['grounds_not_given' if x == 'grounds_not_given' else 'grounds_given' for x in labels]


def shares(named, control, doc, seed=SEED, draws=DRAWS) -> dict:
    """Shares changed to "grounds not given" under both removals, with document-bootstrap intervals."""
    named, control = np.asarray(named, float), np.asarray(control, float)
    d = np.unique(doc, return_inverse=True)[1]
    by = [np.flatnonzero(d == k) for k in range(d.max() + 1)]
    sn, sc, df = [], [], []
    for row in es.document_draws(len(by), draws, seed):
        at = np.concatenate([by[k] for k in row])
        sn.append(named[at].mean())
        sc.append(control[at].mean())
        df.append(named[at].mean() - control[at].mean())
    return {'tested': len(named), 'documents': len(by), 'named': float(named.mean()), 'named_ci': es.interval(np.array(sn)),
            'control': float(control.mean()), 'control_ci': es.interval(np.array(sc)),
            'difference': float(named.mean() - control.mean()), 'difference_ci': es.interval(np.array(df))}


def part_b(items, labels, b_replies) -> dict:
    plan = b_plan(items, labels)
    docs = {it['item']: it['doc'] for it in items}
    out = {}
    for p in MODELS:
        pl = plan[p]
        n_, c_, d_, missing = [], [], [], 0
        for item, named, control in pl['tested']:
            rn, rc = b_replies.get((item, p, 'named_removed')), b_replies.get((item, p, 'control_removed'))
            if not rn or not rc:
                missing += 1
                continue
            n_.append(rn['label'] == 'grounds_not_given')
            c_.append(rc['label'] == 'grounds_not_given')
            d_.append(docs[item])
        got = shares(n_, c_, d_) if n_ else {'tested': 0}
        got['reading'] = reading_b(got['tested'], got.get('named', 0.0), got.get('control', 0.0)) if n_ else (
            'NOT DECIDED (nothing tested)')
        out[p] = got | {'grounds_given': pl['grounds_given'], 'self_only': pl['self_only'],
                        'self_only_share': pl['self_only'] / pl['grounds_given'] if pl['grounds_given'] else None,
                        'left_out_too_few_others': pl['left_out'], 'named_items': pl['named'],
                        'chosen': len(pl['tested']), 'unanswered': missing,
                        'after_named': {x: sum(1 for item, *_ in pl['tested'] if (b_replies.get(
                            (item, p, 'named_removed')) or {}).get('label') == x) for x in LABELS},
                        'after_control': {x: sum(1 for item, *_ in pl['tested'] if (b_replies.get(
                            (item, p, 'control_removed')) or {}).get('label') == x) for x in LABELS}}
    return out


def part_a(items, labels) -> dict:
    a, b = MODELS
    lab = lambda p, it: (labels.get((it['item'], p, 'full')) or {}).get('label')
    per = {p: {x: sum(lab(p, it) == x for it in items) for x in LABELS} | {
        'unparsed_or_missing': sum(lab(p, it) not in LABELS for it in items)} for p in MODELS}
    both = [it for it in items if lab(a, it) in LABELS and lab(b, it) in LABELS]
    la, lb, doc = [lab(a, it) for it in both], [lab(b, it) for it in both], [it['doc'] for it in both]
    three = ec.agreement(la, lb, doc)
    two = ec.agreement(two_way(la), two_way(lb), doc)
    return {'per_model': per, 'three_way': three, 'reading': reading_a(three['kappa'], three['kappa_ci'][0]),
            'two_way': {k: two[k] for k in ('items', 'raw', 'raw_ci', 'kappa', 'kappa_ci', 'table')},
            'self_in_grounds': {p: sum('self' in ((labels.get((it['item'], p, 'full')) or {}).get('grounds') or [])
                                       for it in items) for p in MODELS}}


def secondary(out, frozen, items, labels) -> dict:
    """The pilot's EP-23 reading on items both critics label the same claim with the same verdict."""
    paths = frozen['sample']['paths']
    inner = json.loads((Path(paths['anchor']) / 'freeze.json').read_text())
    a, b = MODELS
    lab = lambda p, it: (labels.get((it['item'], p, 'full')) or {}).get('label')
    agreed = [it for it in items if lab(a, it) == lab(b, it) and lab(a, it) in ('grounds_given', 'grounds_not_given')]
    y = np.array([lab(a, it) == 'grounds_not_given' for it in agreed])
    texts = [it['masked'] for it in agreed]
    X = ec._vectors(paths, agreed).astype(float)
    rows = ea.load(inner['paths'], inner['read']['dropped'])
    r = np.array([it['row'] for it in agreed], int)
    d, pos = rows['doc'][r], rows['pos'][r]
    area = rows['area'][d][:, None] == np.unique(rows['area'][d])[None, :]
    base = np.column_stack([np.log(rows['words'][r]), pos, pos ** 2, area])
    cues = ea.cue_scores(texts)
    markers = ea.marker_scores(texts, [d_ for _, d_ in ec.ROWS.values()], ec.LEXICON)
    dirs = ea.directions({'pairs': paths['pairs'], 'pair_vectors': str(Path(paths['pair_vectors']) / 'pair-vectors.npy'),
                          'pair_index': str(Path(paths['pair_vectors']) / 'pair-vectors.json')})
    score_rows = {}
    for j, (name, (kind, dim)) in enumerate(ec.ROWS.items()):
        col = markers[:, j:j + 1]
        score_rows[name] = ((X @ dirs[dim])[:, None], col) if kind == 'direction' else (col, None)
    random_dirs = ed.random_directions(X.shape[1], ea.RANDOM_SEEDS * 2, ec.SEED).T
    fits = esu.Fits(Path(out) / 'fits.json', ec.file_sha(Path(out) / 'freeze.json'))
    return ec.ep23(y, d, base, X, cues, score_rows, random_dirs, markers, keep=fits) | {'held_vectors': int(len(X))}


def report(out, with_secondary=True) -> dict:
    out = Path(out)
    frozen = check_frozen(out)
    items = _items(out)
    labels = replies(out / 'labels.jsonl', frozen['prompt_sha256'])
    b_rep = replies(out / 'intervene.jsonl', frozen['prompt_sha256'])
    calls = {}
    for name in ('labels', 'intervene'):
        log = list(_log(out / f'{name}.jsonl'))
        calls[name] = {e: sum(r.get('event') == e for r in log) for e in ('sent', 'error', 'reply')} | {
            p: sum(r.get('event') == 'sent' and r['provider'] == p for r in log) for p in MODELS}
    calls['prior'] = frozen['prior_calls']
    calls['total'] = _prior_total(frozen) + calls['labels']['sent'] + calls['intervene']['sent']
    result = {'freeze_sha256': ec.file_sha(out / 'freeze.json'), 'calls': calls, 'part_a': part_a(items, labels),
              'expected': frozen['expected'], 'part_b': part_b(items, labels, b_rep)}
    if with_secondary:
        result['secondary_ep23'] = secondary(out, frozen, items, labels)
    result = ea._plain(json.loads(json.dumps(result, default=float)))
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('smoke').add_argument('--out', required=True)
    d = sub.add_parser('develop')
    for k in ('out', 'pilot', 'draft'):
        d.add_argument('--' + k, required=True)
    d.add_argument('--reading-only', action='store_true')
    s = sub.add_parser('sample')
    for k in ('out', 'pilot', 'anchor', 'support', 'converted', 'pairs', 'pair-vectors'):
        s.add_argument('--' + k, required=True)
    for name in ('freeze', 'label', 'intervene'):
        sub.add_parser(name).add_argument('--out', required=True)
    r = sub.add_parser('report')
    r.add_argument('--out', required=True)
    r.add_argument('--no-secondary', action='store_true')
    a = p.parse_args(argv)
    if a.cmd == 'smoke':
        print(json.dumps(smoke(a.out)))
    elif a.cmd == 'develop':
        got = dev_reading(a.out, a.pilot, a.draft) if a.reading_only else develop(a.out, a.pilot, a.draft)
        print(json.dumps(got))
    elif a.cmd == 'sample':
        got = sample(a.out, a.pilot, a.anchor, a.support, a.converted, a.pairs, a.pair_vectors)
        print(json.dumps({k: v for k, v in got.items() if k not in ('paths', 'inputs')}))
    elif a.cmd == 'freeze':
        got = freeze(a.out)
        print('frozen', got['frozen_at'], 'sha256', ec.file_sha(Path(a.out) / 'freeze.json'), 'prompt',
              got['prompt_sha256'], 'prior calls', json.dumps(got['prior_calls']))
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    elif a.cmd == 'intervene':
        print(json.dumps(intervene(a.out)))
    else:
        got = report(a.out, not a.no_secondary)
        pa = got['part_a']
        print(json.dumps({'calls': got['calls'], 'reading_a': pa['reading'],
                          'kappa': pa['three_way']['kappa'], 'kappa_ci': pa['three_way']['kappa_ci'],
                          'part_b': {p: (v['reading'], v.get('named'), v.get('control')) for p, v in got['part_b'].items()},
                          'secondary': (got.get('secondary_ep23') or {}).get('reading')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
