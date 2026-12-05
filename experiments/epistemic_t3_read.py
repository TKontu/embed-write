"""EP-39: T3 by stand-in readers, and the level of "agrees" for general. LLM-built figures; no expert judgment.

Two D-019 trial readers (MiniMax-M3 and deepseek-v4-flash, both LLMs; D-031 names them stand-ins for "a reader outside
the pair writers' model family") read seeded samples of version-3 sentences blind, each with one sentence before and
after, and answer one plain question per detector. They never see the score, the group or the marker.

- Part A, T3 per detector (general high pole, attribution frame): marker-free sentences in the top fiftieth of the
  detector's direction score (frozen version-3 run, headline directions of ep17), and marker-free sentences from the rest
  as blind controls.
- Part B, the level for general: marked general sentences that the median level (``epistemic_page_results.agrees``, the
  ``median`` candidate of ``epistemic_level_table``) removes, and marked general sentences it keeps.

The frozen ``RULES`` decide; nothing else is read into the record. Callers, in this order (its own command line;
unwired by design, row EP-39)::

    python -m experiments.epistemic_t3_read sample --root ROOT --out OUT
    python -m experiments.epistemic_t3_read freeze --root ROOT --out OUT --prior-calls N
    python -m experiments.epistemic_t3_read label  --out OUT     (resumable; never a second freeze)
    python -m experiments.epistemic_t3_read report --out OUT

``ROOT`` is the private output folder (``epistemic-dims`` and ``epistemic-corpus-v3`` below it). OUT is private and
gitignored: the sample and raw replies stay there. Memory: sentence texts are streamed (only numbers per sentence are
held, plus the texts of the sampled rows and their neighbours); vectors are memory-mapped through
``epistemic_run_v3.scores``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_critic as critic
from experiments import epistemic_family_read as fr
from experiments import trial_provider as tp

HERE = Path(__file__).resolve().parent
SEED, SHARE, TOP = 3913, 0.10, 50  # TOP: the top fiftieth of the kept sentences by score
GENERAL, FRAME = 'general_particular', 'attribution_frame'
SIZES = {'top': 30, 'control': 30, 'kept': 60, 'removed': 60}
GROUPS = (f'{GENERAL}/top', f'{GENERAL}/control', f'{FRAME}/top', f'{FRAME}/control', 'level/kept', 'level/removed')
MAX_CALLS, ATTEMPTS, BACKOFF = 600, 3, 2.0
MODELS = fr.MODELS  # ('minimax', 'deepseek')
ANSWERS = fr.ANSWERS  # yes = the pole
LEAST_TOP, SHARE_POLE, LEAST_GAP, CI_LEVEL, BOOT, BOOT_SEED = 20, 2 / 3, 0.15, 0.90, 2000, 3914
PROMPT_VERSION = 1
_HEAD = '''You read one sentence from a document, shown with the sentence before and the sentence after it.
The sentence to judge is marked with >>> and <<<.

'''
_TAIL = '''
Reply with exactly one word: yes, no or unsure.

{before}
>>> {sentence} <<<
{after}'''
QUESTIONS = {
    GENERAL: 'is the sentence general: yes / no / unsure',
    FRAME: 'does the sentence frame its statement as coming from a source: yes / no / unsure'}
PROMPTS = {
    GENERAL: _HEAD + 'Question: ' + QUESTIONS[GENERAL] + '''
- yes: the sentence is about a kind of thing, or states what holds as a rule (for things of a kind, usually, whenever).
- no: it is about one particular occasion, one particular thing, person or event.
- unsure: you cannot tell.
''' + _TAIL,
    FRAME: _HEAD + 'Question: ' + QUESTIONS[FRAME] + '''
- yes: the statement is presented as coming from a source (a person, a study, a document, an organisation).
- no: it is not; the writer states it in their own voice, or it is a title, a heading or a list entry.
- unsure: you cannot tell.
''' + _TAIL}
RULES = {
    'usable': 'an answer yes or no; unsure, unparsed and missing are not usable. A reader\'s rate = yes among its usable '
              'answers in the group; yes is the pole (general; framed as coming from a source)',
    't3': f'per detector: PASS if both readers each read at least two in three of the top sentences as the pole, on at '
          f'least {LEAST_TOP} usable top items each, AND each reader\'s rate on the top sentences is above its rate on the '
          f'controls; FAIL if either reader is under two in three (on at least {LEAST_TOP} usable top items); otherwise '
          f'NOT DECIDED. Fewer than {LEAST_TOP} top sentences in the population: T3 cannot be read (the bar is not '
          'lowered). Reported per reader and on items both answer alike, with agreement and kappa. A T3 pass makes the '
          'detector eligible to be read as a score under D-029; no gate code and no page is changed here',
    'level': f'general: adopt the MEDIAN level if, for both readers, rate(kept) minus rate(removed) is at least '
             f'{LEAST_GAP} and the pooled difference\'s {CI_LEVEL:.0%} bootstrap interval (resampling sentences within '
             f'each group, {BOOT} draws, seed {BOOT_SEED}; pooled = yes over usable answers of both readers) lies above '
             '0; otherwise MARKER ALONE. Both rates reported per reader',
    'least_top': LEAST_TOP, 'share_pole': SHARE_POLE, 'least_gap': LEAST_GAP, 'ci_level': CI_LEVEL, 'boot': BOOT,
    'boot_seed': BOOT_SEED}
DEFINITIONS = {
    'kept': 'kept version-3 sentences (first occurrence of the text), as in ep32 and level-table-r313',
    'score': 'the projection of each sentence on the headline direction of ep17 (length-bounded pairs, headline writers), '
             'epistemic_run_v3.scores with the model hashes of the ep30 freeze',
    'marker_free': 'no lexicon-6 match on any of the six dimensions and no wide-family word (as the EP-34 unmarked group)',
    'top': f'the top fiftieth of the kept sentences by the detector\'s score (the n // {TOP} highest, '
           'ties by row order); top sentences = marker-free among them; controls = marker-free among the rest',
    'level': 'marked general sentences = the general high marked group (lexicon 6); kept = the median level agrees '
             '(score at or above the median of the same document\'s reference sentences, epistemic_page_results.agrees); '
             'removed = it does not',
    'draw': f'per group, seed {SEED} plus the group number: epistemic_critic.draw (no document above {SHARE:.0%} of the '
            'group size); when that cannot fill the group, one seeded permutation without the cap; fewer rows than asked: '
            'all of them',
    'context': 'the sentence before and after in the sentence file, when of the same document; else empty',
    'order': f'items of all groups shuffled together, seed {SEED}, numbered i000.. after shuffling; the group is never sent'}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


PROMPTS_SHA256 = _sha(json.dumps(PROMPTS, sort_keys=True))


def detector_of(group: str) -> str:
    """The question an item gets: Part B reads the general question."""
    head = group.split('/')[0]
    return GENERAL if head == 'level' else head


# --- sample -----------------------------------------------------------------------------------------

def top_mask(score) -> np.ndarray:
    """The n // ``TOP`` highest scores (ties by row order)."""
    score = np.asarray(score, float)
    out = np.zeros(len(score), bool)
    out[np.argsort(-score, kind='stable')[:len(score) // TOP]] = True
    return out


def choose(rows, doc, size: int, seed: int) -> tuple[np.ndarray, str]:
    """(sorted rows, how): all when ``size`` or fewer; else the capped draw, else an uncapped seeded permutation."""
    rows, doc = np.asarray(rows), np.asarray(doc)
    if len(rows) <= size:
        return np.sort(rows), 'all'
    try:
        return critic.draw(rows, doc, size, SHARE, seed), 'capped'
    except SystemExit:
        return np.sort(rows[np.random.default_rng(seed).permutation(len(rows))[:size]]), 'uncapped'


def pools(scores: dict, free, group, agree) -> dict:
    """{group name: positions into the kept sentences}; ``scores``: {detector: score of each kept sentence}."""
    free, group, agree = (np.asarray(x, bool) for x in (free, group, agree))
    out = {}
    for d in (GENERAL, FRAME):
        top = top_mask(scores[d])
        out[f'{d}/top'] = np.flatnonzero(top & free)
        out[f'{d}/control'] = np.flatnonzero(~top & free)
    out['level/kept'] = np.flatnonzero(group & agree)
    out['level/removed'] = np.flatnonzero(group & ~agree)
    return out


def pick(pool: dict, doc) -> tuple[dict, dict]:
    """({group: sorted positions}, {group: how drawn})."""
    chosen, how = {}, {}
    for k, g in enumerate(GROUPS):
        rows = pool[g]
        chosen[g], how[g] = choose(rows, np.asarray(doc)[rows], SIZES[g.split('/')[1]], SEED + k)
    return chosen, how


def make_items(units_file, chosen: dict, seed=SEED) -> list[dict]:
    """Items (one per group and row; a row may sit in two groups) with one sentence of context, shuffled and numbered."""
    pairs = [(int(r), g) for g in GROUPS for r in chosen.get(g, ())]
    want = {r + k for r, _ in pairs for k in (-1, 0, 1)}
    held = {i: (u['doc'], u['text']) for i, u in enumerate(ec.read_jsonl(units_file)) if i in want}

    def near(r, k):
        x = held.get(r + k)
        return x[1] if x and x[0] == held[r][0] else ''
    items = [{'row': r, 'doc': int(held[r][0]), 'group': g, 'detector': detector_of(g), 'before': near(r, -1),
              'sentence': held[r][1], 'after': near(r, 1)} for r, g in pairs]
    order = np.random.default_rng(seed).permutation(len(items))
    return [{'item': f'i{k:03d}', **items[j]} for k, j in enumerate(order)]


def prompt(item) -> str:
    return PROMPTS[item['detector']].format(before=item['before'], sentence=item['sentence'], after=item['after'])


def _inputs(root) -> dict:
    from experiments import epistemic_page_results as pr
    return pr.inputs_of(root)


def _code() -> dict:
    return {p.name: ec.sha256(p) for p in (Path(__file__).resolve(), HERE / 'epistemic_family_read.py',
                                           HERE / 'epistemic_level_table.py', HERE / 'epistemic_page_results.py',
                                           HERE / 'epistemic_run_v3.py', HERE / 'epistemic_dims.py',
                                           HERE / 'epistemic_markers.py', HERE / 'epistemic_distinct.py')}


def numbers(root) -> dict:
    """Kept rows, scores, marker-free, the general marked group and the median level, as ep32 / level-table-r313 build them;
    refuses unless reference, groups, point T1 and the median's removed count are those of ep32 and the level table."""
    from experiments import epistemic_dims as dims
    from experiments import epistemic_distinct as distinct
    from experiments import epistemic_level_table as lt
    from experiments import epistemic_page_results as pr
    from experiments import epistemic_run_v3 as rv
    from experiments import epistemic_stats as es
    inputs = _inputs(root)
    e, units = Path(root) / 'epistemic-dims', Path(root) / 'epistemic-corpus-v3' / 'units'
    r32 = json.loads(inputs['ep32 run.json'].read_text())
    f30 = json.loads(inputs['ep30 freeze.json'].read_text())
    nums = dims.load_numbers(units, (dims.LEXICON,))
    keep = nums['keep']
    axes = dims.axes_of(nums, dims.LEXICON)
    marks = {d: {k: axes[d][k] for k in ('high', 'low', 'marked', 'free')} for d in dims.JUDGED}
    marks[pr.ep.GENERAL]['free'] = ~axes[pr.ep.GENERAL]['marked']
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(pr.ep.GENERAL)]
    features = {'past auxiliary': past, 'negation': distinct.negation(units, keep)}
    doc, words = nums['doc'][keep], nums['words'][keep]
    reference = distinct.variant_inputs('frozen', {'scores': {}, 'marks': marks, 'features': features, 'doc': doc,
                                                   'words': words})['reference']
    sc = rv.scores(e / 'v3-vectors', dims.UNIT, rv.directions(e / 'ep17', {'length': True}, list(pr.SHOWN)),
                   f30['vector_marks'][dims.UNIT]['model_sha256'], f30['pair_vectors_model'])
    sc = {d: s[keep] for d, s in sc.items()}
    counts = nums['counts'][dims.LEXICON]
    free = ~((counts.sum(axis=(0, 2)) > 0) | nums['wide'][dims.LEXICON].any(axis=1))[keep]
    group = marks[GENERAL]['high']
    agree, _ = pr.agrees(sc[GENERAL], reference, doc)
    one = es.document_draws(r32['documents'], 1, 0)
    faults = []
    if int(reference.sum()) != r32['reference']:
        faults.append('reference differs from ep32')
    for d in pr.SHOWN:
        if int(marks[d]['high'].sum()) != r32['t1'][d]['raw']['n']:
            faults.append(f'{d}: marked group differs from ep32')
        if abs(es.within_auc(sc[d], marks[d]['high'], reference, doc, one)[0] - r32['t1'][d]['raw']['auc']) > pr.SAME:
            faults.append(f'{d}: point T1 differs from ep32')
    e_med = lt.EXPECTED_MEDIAN[GENERAL]
    if (int(group.sum()), int((group & ~agree).sum())) != (e_med['marked'], e_med['removed']):
        faults.append('general: the median level differs from level-table-r313')
    if faults:
        raise SystemExit(f'refused: {"; ".join(faults)}')
    return {'kept_rows': np.flatnonzero(keep), 'doc': doc, 'scores': sc, 'free': free, 'group': group, 'agree': agree,
            'units_file': units / f'units-{dims.UNIT}.jsonl', 'inputs': inputs}


def sample(root, out) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the sample is fixed')
    out.mkdir(parents=True, exist_ok=True)
    n = numbers(root)
    pool = pools(n['scores'], n['free'], n['group'], n['agree'])
    chosen, how = pick(pool, n['doc'])
    rows = {g: n['kept_rows'][p] for g, p in chosen.items()}
    items = make_items(n['units_file'], rows)
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    record = {'sample_sha256': ec.sha256(out / 'sample.jsonl'), 'seed': SEED, 'sizes': SIZES, 'share': SHARE,
              'kept': int(len(n['kept_rows'])), 'marker_free': int(n['free'].sum()),
              'top_per_detector': int(len(n['kept_rows']) // TOP),
              'population': {g: int(len(p)) for g, p in pool.items()}, 'drawn': {g: int(len(c)) for g, c in chosen.items()},
              'how': how, 'documents': {g: int(len(np.unique(n['doc'][c]))) for g, c in chosen.items()},
              'largest_per_document': {g: int(np.bincount(n['doc'][c]).max()) if len(c) else 0 for g, c in chosen.items()},
              'inputs': {k: ec.sha256(p) for k, p in n['inputs'].items()}, 'definitions': DEFINITIONS}
    (out / 'sample.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


# --- freeze -----------------------------------------------------------------------------------------

def freeze(root, out, prior_calls: int) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume label, never a second freeze')
    if (out / 'labels.jsonl').exists():
        raise SystemExit('refused: labels exist without a freeze')
    meta = json.loads((out / 'sample.json').read_text())
    if ec.sha256(out / 'sample.jsonl') != meta['sample_sha256']:
        raise SystemExit('refused: sample.jsonl differs from sample.json')
    if root is not None and {k: ec.sha256(p) for k, p in _inputs(root).items()} != meta['inputs']:
        raise SystemExit('refused: inputs differ from sample.json')
    record = {'sample_sha256': meta['sample_sha256'], 'sample': {k: v for k, v in meta.items() if k != 'sample_sha256'},
              'questions': QUESTIONS, 'prompts': PROMPTS, 'prompt_version': PROMPT_VERSION, 'prompts_sha256': PROMPTS_SHA256,
              'models': {p: tp.PROVIDERS[p][2] for p in MODELS}, 'temperature': 0, 'answers': list(ANSWERS),
              'max_calls': MAX_CALLS, 'attempts_per_item': ATTEMPTS, 'prior_calls': prior_calls, 'rules': RULES,
              'seed': SEED, 'code_sha256': _code(), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def check_frozen(out) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json; freeze before any label')
    frozen = json.loads((out / 'freeze.json').read_text())
    if ec.sha256(out / 'sample.jsonl') != frozen['sample_sha256'] or frozen['prompts_sha256'] != PROMPTS_SHA256:
        raise SystemExit('refused: the sample or the prompts differ from freeze.json')
    return frozen


# --- label ------------------------------------------------------------------------------------------

def label_items(items, models, log_path, prompt_hash, max_calls=MAX_CALLS, prior_calls=0, attempts=ATTEMPTS,
                backoff=BACKOFF) -> dict:
    """As ``epistemic_family_read.label_items``, with the prompt of each item's detector."""
    log = fr._log
    done = fr.read_labels(log_path, prompt_hash)
    state = {'calls': prior_calls + sum(1 for r in log(log_path) if r.get('event') == 'sent'), 'new': 0, 'failed': 0,
             'cap': False}
    with open(log_path, 'a', encoding='utf-8') as fh:
        def write(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
        for item in items:
            for provider, model in models.items():
                if (item['item'], provider) in done:
                    continue
                for attempt in range(1, attempts + 1):
                    if state['calls'] >= max_calls:
                        state['cap'] = True
                        break
                    state['calls'] += 1
                    state['new'] += 1
                    base = {'item': item['item'], 'provider': provider, 'attempt': attempt, 'prompt_sha256': prompt_hash}
                    write({'event': 'sent', **base})
                    t = time.time()
                    try:
                        reply = model(prompt(item), temperature=0)
                    except tp.TrialProviderError as exc:
                        write({'event': 'error', **base, 'error': str(exc)})
                        if not exc.retryable or attempt == attempts:
                            state['failed'] += 1
                            break
                        time.sleep(backoff * attempt)
                        continue
                    write({'event': 'reply', **base, 'model': model.model_id, 'label': fr.parse(reply), 'reply': reply,
                           'seconds': round(time.time() - t, 2), 'meta': getattr(model, 'last_reply_meta', None)})
                    break
                if state['cap']:
                    break
            if state['cap']:
                break
    return {'calls': state['calls'], 'new_calls': state['new'], 'failed': state['failed'],
            'stopped_at_cap': state['cap'], 'answered': len(fr.read_labels(log_path, prompt_hash))}


def label(out) -> dict:
    frozen = check_frozen(out)
    items = list(ec.read_jsonl(Path(out) / 'sample.jsonl'))
    models = {p: tp.cloud_model(p) for p in MODELS}
    return label_items(items, models, Path(out) / 'labels.jsonl', frozen['prompts_sha256'], frozen['max_calls'],
                       frozen['prior_calls'], frozen['attempts_per_item'])


# --- report -----------------------------------------------------------------------------------------

def tally(items, got, group: str) -> dict:
    """Per reader the answers and rate; agreed (both alike yes or no) count and rate; agreement and kappa."""
    mine = [it for it in items if it['group'] == group]
    row = {'items': len(mine)}
    for p in MODELS:
        labels = [got.get((it['item'], p), 'missing') for it in mine]
        usable = labels.count('yes') + labels.count('no')
        row[p] = {**{x: labels.count(x) for x in ANSWERS}, 'unparsed': labels.count(None),
                  'no reply': labels.count('missing'), 'usable': usable,
                  'rate': labels.count('yes') / usable if usable else None}
    a, b = MODELS
    agreed = [got[(it['item'], a)] for it in mine
              if got.get((it['item'], a)) in ('yes', 'no') and got.get((it['item'], a)) == got.get((it['item'], b))]
    row['agreed'], row['agreed_yes'] = len(agreed), agreed.count('yes')
    row['agreed_rate'] = agreed.count('yes') / len(agreed) if agreed else None
    both = [it for it in mine if got.get((it['item'], a)) in ANSWERS and got.get((it['item'], b)) in ANSWERS]
    la, lb = [got[(it['item'], a)] for it in both], [got[(it['item'], b)] for it in both]
    row['both_answered'] = len(both)
    row['raw_agreement'] = float(np.mean([x == y for x, y in zip(la, lb)])) if both else None
    row['kappa'] = float(fr.kappa(la, lb)) if both else None
    return row


def decide_t3(top: dict, control: dict, population: int) -> dict:
    """The frozen T3 rule on two ``tally`` rows."""
    if population < LEAST_TOP:
        return {'reading': 'CANNOT BE READ', 'why': f'{population} top sentences, under {LEAST_TOP}'}
    low = [p for p in MODELS if top[p]['usable'] < LEAST_TOP]
    under = [p for p in MODELS if p not in low and top[p]['rate'] < SHARE_POLE]
    if under:
        return {'reading': 'FAIL', 'why': f'under two in three: {", ".join(under)}'}
    if low:
        return {'reading': 'NOT DECIDED', 'why': f'fewer than {LEAST_TOP} usable top answers: {", ".join(low)}'}
    above = all(control[p]['rate'] is not None and top[p]['rate'] > control[p]['rate'] for p in MODELS)
    if not above:
        return {'reading': 'NOT DECIDED', 'why': 'both at two in three or more, but not every top rate above its control rate'}
    return {'reading': 'PASS', 'why': 'both readers at two in three or more, each above its control rate'}


def pooled_gap(items, got, boot=BOOT, seed=BOOT_SEED, level=CI_LEVEL) -> dict:
    """rate(kept) - rate(removed), yes over usable answers of both readers; bootstrap over sentences within each group."""
    def per(group):
        yes, use = [], []
        for it in items:
            if it['group'] == group:
                ans = [got.get((it['item'], p)) for p in MODELS]
                yes.append(sum(a == 'yes' for a in ans))
                use.append(sum(a in ('yes', 'no') for a in ans))
        return np.array(yes, float), np.array(use, float)
    (yk, uk), (yr, ur) = per('level/kept'), per('level/removed')
    if not uk.sum() or not ur.sum():
        return {'gap': None, 'ci': [None, None]}
    gap = yk.sum() / uk.sum() - yr.sum() / ur.sum()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        i, j = rng.integers(0, len(yk), len(yk)), rng.integers(0, len(yr), len(yr))
        if uk[i].sum() and ur[j].sum():
            draws.append(yk[i].sum() / uk[i].sum() - yr[j].sum() / ur[j].sum())
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(draws, [tail, 100 - tail])
    return {'gap': float(gap), 'ci': [float(lo), float(hi)], 'rate_kept': float(yk.sum() / uk.sum()),
            'rate_removed': float(yr.sum() / ur.sum()), 'usable_kept': int(uk.sum()), 'usable_removed': int(ur.sum())}


def decide_level(kept: dict, removed: dict, pooled: dict) -> dict:
    gaps = {p: (kept[p]['rate'] - removed[p]['rate'] if kept[p]['rate'] is not None and removed[p]['rate'] is not None
                else None) for p in MODELS}
    each = all(g is not None and g >= LEAST_GAP for g in gaps.values())
    above = pooled['ci'][0] is not None and pooled['ci'][0] > 0
    return {'gaps': gaps, 'each_at_least': each, 'pooled_ci_above_0': above,
            'reading': 'MEDIAN' if each and above else 'MARKER ALONE'}


def summarise(items, got, population: dict) -> dict:
    groups = {g: tally(items, got, g) for g in GROUPS}
    t3 = {d: decide_t3(groups[f'{d}/top'], groups[f'{d}/control'], population[f'{d}/top']) for d in (GENERAL, FRAME)}
    pooled = pooled_gap(items, got)
    return {'groups': groups, 't3': t3, 'level': {**decide_level(groups['level/kept'], groups['level/removed'], pooled),
                                                    'pooled': pooled}}


def report(out) -> dict:
    out = Path(out)
    frozen = check_frozen(out)
    items = list(ec.read_jsonl(out / 'sample.jsonl'))
    got = fr.read_labels(out / 'labels.jsonl', frozen['prompts_sha256'])
    log = list(fr._log(out / 'labels.jsonl'))
    calls = {'prior': frozen['prior_calls'], 'sent': sum(r.get('event') == 'sent' for r in log),
             'errors': sum(r.get('event') == 'error' for r in log), 'replies': sum(r.get('event') == 'reply' for r in log)}
    calls['total'] = calls['prior'] + calls['sent']
    result = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'calls': calls,
              **summarise(items, got, frozen['sample']['population'])}
    result = json.loads(json.dumps(result, default=float))
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--root', required=True)
    s.add_argument('--out', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--root', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--prior-calls', type=int, required=True, help='calls made before the freeze (smoke calls)')
    for name in ('label', 'report'):
        sub.add_parser(name).add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'sample':
        got = sample(a.root, a.out)
        print(json.dumps({k: got[k] for k in ('sample_sha256', 'kept', 'marker_free', 'top_per_detector', 'population',
                                              'drawn', 'how', 'documents', 'largest_per_document')}))
    elif a.cmd == 'freeze':
        got = freeze(a.root, a.out, a.prior_calls)
        print('frozen', got['frozen_at'], 'sha256', ec.sha256(Path(a.out) / 'freeze.json'), 'sample', got['sample_sha256'])
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    else:
        got = report(a.out)
        print(json.dumps({k: got[k] for k in ('calls', 'groups', 't3', 'level')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
