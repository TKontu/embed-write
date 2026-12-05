"""EP-05 critic pilot (D-026, D-027, D-019 trial models). Figures are LLM-built; both critics are LLMs.

Two cloud trial critics read a seeded sample of claim units of the version-2 frame, each with its neighbourhood, and
mark whether grounds for the claim are given there. Agreement between them is reported; then, on the items both
label the same claim with the same verdict, the EP-23 reading rule of ``epistemic_support`` asks whether the
general and frame scores and the obligation and hedged word-list scores add to predicting "grounds not given"
beyond the baseline and the sixteen surface cues, the ceiling first. Callers, in this order::

    python -m experiments.epistemic_critic sample --out OUT --anchor DIR --support DIR --converted DIR --pairs DIR \\
        --pair-vectors DIR
    python -m experiments.epistemic_critic freeze --out OUT --prior-calls N
    python -m experiments.epistemic_critic label  --out OUT      (resumable; never a second freeze)
    python -m experiments.epistemic_critic report --out OUT      (resumable: every long fit is kept in fits.json)

Unwired by design: an EP-05 pilot called by its own command line; row EP-05 wires any follow-up. Experiment code,
no flag. Output is private: the sample and raw replies stay under OUT, which must be gitignored.

Scores come only from stored vectors: the masked vectors of the anchor run (anchor-r313) and of the support run
(support-r313, ``reach-vectors``). A unit is sampled only if its masked text has one of them, so all four scores
exist. Memory: the frame is streamed; stored vectors are memory-mapped and only the rows of sampled units are read
(at most ``SIZE`` x 1024 float32 held, plus working copies of the probe as in ``epistemic_support``).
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
from experiments import epistemic_directions as ed
from experiments import epistemic_stats as es
from experiments import epistemic_support as esu
from experiments import trial_provider as tp

SEED, SIZE, SHARE, NEAR = 7305, 400, 0.05, 3
DRAWS = 1000
MAX_CALLS, ATTEMPTS, WORKERS = 900, 3, 4
LABELS = ('grounds_given', 'grounds_not_given', 'not_a_claim')
MODELS = ('minimax', 'deepseek')
LEXICON = 6
# Row name -> (kind, dimension). Directions are of the tracked ep17 pairs; word lists are lexicon 6 marker scores.
ROWS = {'general_particular': ('direction', 'general_particular'),
        'attribution_frame': ('direction', 'attribution_frame'),
        'obligation (word list)': ('markers', 'prescriptive_descriptive'),
        'hedged (word list)': ('markers', 'hedged_asserted')}
CEILING = 'ceiling, full vectors'
TOO_FEW = 'not decided, too few agreed items'
PROMPT_VERSION = 1
PROMPT = '''You read a passage from a document. One sentence in it is marked with >>> and <<<.
Decide one thing about the marked sentence only.

- not_a_claim: it asserts nothing that could be true or false (a heading, a question, an instruction to the reader, a fragment, a definition of a term, a list stub or a reference entry).
- grounds_given: it makes a claim, and grounds for that claim are given in the passage: evidence, data, an observation, a reason or argument, a citation or note mark, or a pointer to where the grounds are (a table, figure, section or source).
- grounds_not_given: it makes a claim, and the passage gives no grounds for it.

Judge only what is written in the passage, not whether the claim is true.
Reply with exactly one of: grounds_given, grounds_not_given, not_a_claim

Passage:
{passage}'''
EXPECTED_AGREEMENT = {
    'raw': 0.65, 'kappa': 0.40,
    'reason': 'Whether grounds are given in reach is a soft judgement, and two models differ most on pointers and on '
              'what is not a claim; moderate agreement is usual for two LLM raters on such a three-way label.'}
EXPECTED_READINGS = {
    CEILING: {'reading': 'not decided', 'reason': 'A few hundred agreed items in about 20 to 30 documents give wide '
                                                 'intervals; the ceiling on citation marks was not decided either.'},
    **{r: {'reading': 'not decided', 'reason': 'Wide intervals on a small agreed set; no score helped on citation marks.'}
       for r in ROWS}}
DEFINITIONS = {
    'population': 'Units of the version-2 frame (sentences) that the anchor run keeps (not a repeat, not excluded by '
                  'its mask rules, at least 4 words) and whose masked text has a stored vector in anchor-r313 or '
                  'support-r313. The anchor and support samples over-represent sentences with a citation mark and '
                  'documents whose authors use marks; the pilot inherits that.',
    'draw': f'Seed {SEED}: one seeded permutation of the population; units are taken in its order and a unit is skipped '
            f'when its document already has {SHARE:.0%} of {SIZE} ({int(SHARE * SIZE)}).',
    'neighbourhood': f'Up to {NEAR} frame units before and after, in the same document and under the same heading. '
                     'Paragraphs are not used: support-r313 could recover them for only 14.1 % of the sentences, and '
                     f'its own reach is {esu.NEAR} sentences under the same heading. The critic sees the unmasked text.',
    'label_y': 'On agreed items (both critics give grounds_given, or both give grounds_not_given): 1 for '
               'grounds_not_given. Items either critic calls not_a_claim, or left unparsed or failed, are out.',
    'too_few': f'The rows are read only when the agreed set has at least {esu.GROUP_MARKED} items of each verdict in at '
               f'least {esu.GROUP_DOCUMENTS} documents each (the limits of epistemic_support for a prediction); '
               f'otherwise the reading is "{TOO_FEW}" and nothing more is made.',
    'baseline': 'log word count of the masked text, place in the document and its square, area of the document.',
    'ceiling': 'full_probe of epistemic_support on the masked vectors (nested ridge penalty), with the baseline and '
               'with baseline and cues, on every pair of fold seeds; judged by epistemic_support.judge against the '
               'baseline, random directions (2 columns), the four marker scores and the cues.',
    'rows': 'Each row alone, with the baseline, by epistemic_support.judge_score, against the baseline, one random '
            'direction, its own lexicon-6 marker score and the cues. For a word-list row the score is the marker '
            'score, so the marker rival is replaced by the baseline (the condition reduces to the baseline one).',
    'reading': 'Per fold-seed pair the anchor reading (helps, no gain, not decided); a row reads what at least '
               f'{esu.SEED_SHARE:.0%} of the pairs give (epistemic_support.over_seeds); "no gain" beside a ceiling '
               'that is not "helps" names it (epistemic_support.with_ceiling). No correction for the number of rows.',
    'agreement': f'Raw agreement and Cohen\'s kappa over the three labels, on items both critics label; 95 % interval '
                 f'by {DRAWS} draws of whole documents, seed {SEED}.'}


def file_sha(path) -> str:
    return eco.sha256(path)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- sample -----------------------------------------------------------------------------------------

def draw(rows, doc, size=SIZE, share=SHARE, seed=SEED) -> np.ndarray:
    """``size`` of ``rows`` in seeded order, no document above ``share`` of ``size``; sorted."""
    rows, doc, cap = np.asarray(rows), np.asarray(doc), int(share * size)
    taken, per = [], {}
    for i in np.random.default_rng(seed).permutation(len(rows)):
        d = int(doc[i])
        if per.get(d, 0) < cap:
            per[d] = per.get(d, 0) + 1
            taken.append(int(rows[i]))
            if len(taken) == size:
                return np.array(sorted(taken))
    raise SystemExit(f'refused: only {len(taken)} units can be drawn with at most {cap} per document')


def neighbourhood(row: int, place: dict, near: int = NEAR) -> list[int]:
    """Rows within ``near`` of ``row`` with the same (document, heading); ``place``: row -> (document, heading)."""
    out = [row]
    for step in (-1, 1):
        r = row + step
        while abs(r - row) <= near and place.get(r) == place[row]:
            out.append(r)
            r += step
    return sorted(out)


def passage(texts, at: int) -> str:
    return '\n'.join(f'>>> {t} <<<' if i == at else t for i, t in enumerate(texts))


def _stores(anchor, support, inner, rows, converted, dropped):
    """Digest of masked text -> (store, row) for the stored masked vectors; refuses vectors of other texts."""
    model = json.loads((Path(anchor) / 'freeze.json').read_text())['inputs']['model_dir']
    known = esu.anchor_texts(inner, rows, anchor, model)
    at = {}
    for i, t in enumerate(known):
        at.setdefault(esu._digest(t), ('anchor', i))
    parts, _ = esu.samples(inner, converted, dropped)
    chosen = np.unique(np.concatenate([np.concatenate([p.ravel(), n]) for _, p, n in parts.values()]))
    texts = ea.masked_texts(inner, parts['all'][0], chosen)
    new = sorted({t for t in texts.values() if esu._digest(t) not in at})
    mark = json.loads((Path(support) / 'reach-vectors.json').read_text())
    if (mark['texts_sha256'] != _sha(json.dumps(new)) or mark['model_sha256'] != model
            or not mark['done'] == mark['count'] == len(new)):
        raise SystemExit('refused: the reach vectors of the support run are of other texts or incomplete')
    at |= {esu._digest(t): ('reach', j) for j, t in enumerate(new)}
    return at, len(known), len(new)


def sample(out, anchor, support, converted, pairs, pair_vectors) -> dict:
    """Write ``sample.jsonl`` (private) and ``sample.json``. No call is made."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the sample is fixed')
    frozen = json.loads((Path(anchor) / 'freeze.json').read_text())
    inner, dropped = frozen['paths'], frozen['read']['dropped']
    rows = ea.load(inner, dropped)
    at, n_known, n_new = _stores(anchor, support, inner, rows, converted, dropped)
    eligible, where = [], {}
    for i, u in enumerate(eco.read_jsonl(inner['units'])):
        if rows['keep'][i] and rows['label'][i] != ea.EXCLUDED:
            hit = at.get(esu._digest(ea.mask(u['text'])[0]))
            if hit:
                eligible.append(i)
                where[i] = hit
    eligible = np.array(eligible)
    chosen = draw(eligible, rows['doc'][eligible])
    want = {r for c in chosen for r in range(c - NEAR, c + NEAR + 1)}
    place, text, masked = {}, {}, {}
    for i, r in enumerate(eco.read_jsonl(inner['frame'])):
        if i in want:
            place[i], text[i] = (r['doc_id'], (r.get('context') or {}).get('heading')), r['text']
    for i, u in enumerate(eco.read_jsonl(inner['units'])):
        if i in set(chosen.tolist()):
            masked[i] = ea.mask(u['text'])[0]
    # every direction of the rows must be buildable from stored pair vectors
    dirs = ea.directions({'pairs': pairs, 'pair_vectors': str(Path(pair_vectors) / 'pair-vectors.npy'),
                          'pair_index': str(Path(pair_vectors) / 'pair-vectors.json')})
    if missing := [d for k, d in ROWS.values() if k == 'direction' and d not in dirs]:
        raise SystemExit(f'refused: no direction for {missing}')
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for c in chosen.tolist():
            near = neighbourhood(c, place)
            fh.write(json.dumps({'item': f'u{c}', 'row': c, 'doc': int(rows['doc'][c]),
                                 'store': list(where[c]), 'masked': masked[c], 'neighbours': len(near) - 1,
                                 'passage': passage([text[r] for r in near], near.index(c))}, ensure_ascii=False) + '\n')
    record = {'sample_sha256': file_sha(out / 'sample.jsonl'), 'seed': SEED, 'size': SIZE, 'share': SHARE,
              'near': NEAR, 'population': len(eligible),
              'population_documents': int(len(np.unique(rows['doc'][eligible]))),
              'documents': int(len(np.unique(rows['doc'][chosen]))),
              'largest_per_document': int(np.bincount(rows['doc'][chosen]).max()),
              'from_store': {s: sum(where[c][0] == s for c in chosen.tolist()) for s in ('anchor', 'reach')},
              'stored_texts': {'anchor': n_known, 'reach': n_new},
              'paths': {'anchor': str(Path(anchor).resolve()), 'support': str(Path(support).resolve()),
                        'converted': str(Path(converted).resolve()), 'pairs': str(Path(pairs).resolve()),
                        'pair_vectors': str(Path(pair_vectors).resolve())},
              'inputs': {'frame': file_sha(inner['frame']), 'units': file_sha(inner['units']),
                         'anchor/masked-vectors.npy': file_sha(Path(anchor) / 'masked-vectors.npy'),
                         'support/reach-vectors.npy': file_sha(Path(support) / 'reach-vectors.npy'),
                         'pair-vectors.npy': file_sha(Path(pair_vectors) / 'pair-vectors.npy'),
                         **{f'pairs/{p.name}': file_sha(p) for p in sorted(Path(pairs).glob('*.jsonl'))}},
              'definitions': {k: DEFINITIONS[k] for k in ('population', 'draw', 'neighbourhood')}}
    (out / 'sample.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


# --- freeze -----------------------------------------------------------------------------------------

def plan() -> dict:
    return {'rows': {r: {'kind': k, 'dimension': d} for r, (k, d) in ROWS.items()}, 'rows_read': len(ROWS),
            'ceiling_first': CEILING, 'lexicon': LEXICON, 'cues': list(ea.CUES),
            'fold_seeds': [list(p) for p in esu.FOLD_SEEDS], 'seed_share': esu.SEED_SHARE,
            'random_directions': ea.RANDOM_SEEDS, 'random_seed': SEED, 'too_few': DEFINITIONS['too_few'],
            'expected_readings': EXPECTED_READINGS, 'correction': 'none for the number of rows'}


def freeze(out, prior_calls: int, inputs=None) -> dict:
    """Write ``freeze.json`` once, before any label."""
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume label, never a second freeze')
    if (out / 'labels.jsonl').exists():
        raise SystemExit('refused: labels exist without a freeze')
    meta = json.loads((out / 'sample.json').read_text())
    if file_sha(out / 'sample.jsonl') != meta['sample_sha256']:
        raise SystemExit('refused: sample.jsonl differs from sample.json')
    record = {'sample_sha256': meta['sample_sha256'], 'sample': {k: v for k, v in meta.items() if k != 'sample_sha256'}
              if inputs is None else inputs,
              'prompt': PROMPT, 'prompt_version': PROMPT_VERSION, 'prompt_sha256': _sha(PROMPT),
              'models': {p: tp.PROVIDERS[p][2] for p in MODELS}, 'temperature': 0, 'labels': list(LABELS),
              'max_calls': MAX_CALLS, 'attempts_per_item': ATTEMPTS, 'prior_calls': prior_calls,
              'expected_agreement': EXPECTED_AGREEMENT, 'plan': plan(), 'definitions': DEFINITIONS, 'seed': SEED,
              'code_sha256': file_sha(Path(__file__)), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def check_frozen(out) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json; freeze before any label')
    frozen = json.loads((out / 'freeze.json').read_text())
    if file_sha(out / 'sample.jsonl') != frozen['sample_sha256'] or frozen['prompt_sha256'] != _sha(PROMPT):
        raise SystemExit('refused: the sample or the prompt differs from freeze.json')
    return frozen


# --- label ------------------------------------------------------------------------------------------

_LABEL = re.compile(r'\b(' + '|'.join(LABELS) + r')\b')


def parse(reply: str):
    found = set(_LABEL.findall(reply.lower()))
    return found.pop() if len(found) == 1 else None


def _log(path):
    try:
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue  # a torn last line after a stop
    except FileNotFoundError:
        return


def read_labels(path, prompt_hash) -> dict:
    """(item, provider) -> label or None (unparsed), for replies to this prompt."""
    return {(r['item'], r['provider']): r['label'] for r in _log(path)
            if r.get('event') == 'reply' and r.get('prompt_sha256') == prompt_hash}


def label_items(items, models, log_path, prompt_hash, max_calls=MAX_CALLS, prior_calls=0, attempts=ATTEMPTS,
                workers=1) -> dict:
    """One answered call per item and model; append-only log; every attempt counts towards ``max_calls``.

    A ``sent`` line is written before each call, so a call cut off by a stop still counts."""
    done = read_labels(log_path, prompt_hash)
    sent = sum(1 for r in _log(log_path) if r.get('event') == 'sent')
    state = {'calls': prior_calls + sent, 'new': 0, 'failed': 0, 'cap': False}
    lock = threading.Lock()
    fh = open(log_path, 'a', encoding='utf-8')

    def write(rec):
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fh.flush()

    def one(item, provider):
        model = models[provider]
        for attempt in range(1, attempts + 1):
            with lock:
                if state['calls'] >= max_calls:
                    state['cap'] = True
                    return
                state['calls'] += 1
                state['new'] += 1
                write({'event': 'sent', 'item': item['item'], 'provider': provider, 'attempt': attempt,
                       'prompt_sha256': prompt_hash})
            t = time.time()
            try:
                reply = model(PROMPT.format(passage=item['passage']), temperature=0)
            except tp.TrialProviderError as exc:
                with lock:
                    write({'event': 'error', 'item': item['item'], 'provider': provider, 'attempt': attempt,
                           'error': str(exc), 'prompt_sha256': prompt_hash})
                if not exc.retryable:
                    break
                time.sleep(0 if workers == 1 else 2 * attempt)
                continue
            with lock:
                write({'event': 'reply', 'item': item['item'], 'provider': provider, 'model': model.model_id,
                       'attempt': attempt, 'label': parse(reply), 'reply': reply, 'seconds': round(time.time() - t, 2),
                       'meta': getattr(model, 'last_reply_meta', None), 'prompt_sha256': prompt_hash})
            return
        with lock:
            state['failed'] += 1

    todo = [(it, p) for it in items for p in models if (it['item'], p) not in done]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda a: one(*a), todo))
    finally:
        fh.close()
    return {'calls': state['calls'], 'new_calls': state['new'], 'failed': state['failed'],
            'stopped_at_cap': state['cap'], 'answered': len(read_labels(log_path, prompt_hash))}


def label(out, workers=WORKERS) -> dict:
    frozen = check_frozen(out)
    items = list(eco.read_jsonl(Path(out) / 'sample.jsonl'))
    models = {p: tp.cloud_model(p) for p in MODELS}
    return label_items(items, models, Path(out) / 'labels.jsonl', frozen['prompt_sha256'], frozen['max_calls'],
                       frozen['prior_calls'], frozen['attempts_per_item'], workers)


# --- report -----------------------------------------------------------------------------------------

def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == x).mean() * (b == x).mean()) for x in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def agreement(a, b, doc) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    d = np.unique(doc, return_inverse=True)[1]
    draws = es.document_draws(int(d.max()) + 1, DRAWS, SEED)
    by = [np.flatnonzero(d == k) for k in range(d.max() + 1)]
    raw, kap = [], []
    for row in draws:
        at = np.concatenate([by[k] for k in row])
        raw.append((a[at] == b[at]).mean())
        kap.append(kappa(a[at], b[at]))
    table = {x: {y: int(((a == x) & (b == y)).sum()) for y in LABELS} for x in LABELS}
    return {'items': len(a), 'documents': len(by), 'raw': float((a == b).mean()), 'raw_ci': es.interval(np.array(raw)),
            'kappa': kappa(a, b), 'kappa_ci': es.interval(np.array(kap)), 'table': table}


def ep23(y, doc, base, X, cues, rows, random_dirs, markers, seeds=esu.FOLD_SEEDS, keep=esu._direct) -> dict:
    """The EP-23 reading on agreed items, ceiling first.

    ``rows``: name -> (score columns, own marker column or None); ``random_dirs``: (dims, k) directions;
    ``markers``: all marker columns, the rival of the ceiling."""
    y, doc = np.asarray(y, bool), np.unique(doc, return_inverse=True)[1]
    counts = {'items': len(y), 'grounds_not_given': int(y.sum()), 'grounds_given': int((~y).sum()),
              'documents_not_given': int(len(np.unique(doc[y]))), 'documents_given': int(len(np.unique(doc[~y]))),
              'documents': int(len(np.unique(doc)))}
    if min(counts['grounds_not_given'], counts['grounds_given']) < esu.GROUP_MARKED or min(
            counts['documents_not_given'], counts['documents_given']) < esu.GROUP_DOCUMENTS:
        return {'counts': counts, 'reading': TOO_FEW}
    noise = (X @ random_dirs).reshape(len(y), ea.RANDOM_SEEDS, -1)  # random directions, scored like the dimensions
    both = np.column_stack([base, cues])
    made, per_row = [], {r: [] for r in rows}
    for seed, inner in seeds:
        rivals = esu.others(y, doc, base, noise, markers, cues, seed)
        (best, chosen), (beside, chosen_cues) = (
            keep(f'seeds {seed} / {inner}{name}', lambda b=b: esu.full_probe(X, y, doc, b, seed, inner))
            for name, b in (('', base), (', cues', both)))
        made.append({'seeds': [seed, inner], 'penalties': chosen, 'penalties_with_cues': chosen_cues}
                    | esu.judge(y, doc, best, beside, rivals))
        one = esu.others(y, doc, base, noise[:, :, :1], markers[:, :0], cues, seed)
        for r, (score, own) in rows.items():
            mine = one | {'markers': esu._model(y, doc, [base, own], seed) if own is not None else one['baseline']}
            per_row[r].append({'seeds': [seed, inner]} | esu.judge_score(y, doc, base, score, cues, mine, seed))
    ceiling = esu.over_seeds(made)
    return {'counts': counts, 'ceiling': ceiling, 'reading': ceiling['reading'],
            'rows': {r: (lambda o: o | {'reading': esu.with_ceiling(o['reading'], ceiling['reading'])})(
                esu.over_seeds(v)) for r, v in per_row.items()}}


def _vectors(paths, items) -> np.ndarray:
    files = {'anchor': Path(paths['anchor']) / 'masked-vectors.npy', 'reach': Path(paths['support']) / 'reach-vectors.npy'}
    out = None
    for name, path in files.items():
        store = np.load(path, mmap_mode='r')
        if out is None:
            out = np.empty((len(items), store.shape[1]), np.float32)
        at = [k for k, it in enumerate(items) if it['store'][0] == name]
        if at:
            out[at] = store[[items[k]['store'][1] for k in at]]
    return out


def report(out) -> dict:
    out = Path(out)
    frozen = check_frozen(out)
    paths = frozen['sample']['paths']
    inner = json.loads((Path(paths['anchor']) / 'freeze.json').read_text())
    where = {'frame': Path(inner['paths']['frame']), 'units': Path(inner['paths']['units']),
             'pair-vectors.npy': Path(paths['pair_vectors']) / 'pair-vectors.npy'}
    for k, v in frozen['sample']['inputs'].items():
        top, _, rest = k.partition('/')
        path = where.get(k) or Path(paths[top]) / rest
        if file_sha(path) != v:
            raise SystemExit(f'refused: {k} differs from freeze.json')
    items = list(eco.read_jsonl(out / 'sample.jsonl'))
    got = read_labels(out / 'labels.jsonl', frozen['prompt_sha256'])
    log = list(_log(out / 'labels.jsonl'))
    calls = {'prior': frozen['prior_calls'], 'sent': sum(r.get('event') == 'sent' for r in log),
             'errors': sum(r.get('event') == 'error' for r in log), 'replies': sum(r.get('event') == 'reply' for r in log)}
    calls['total'] = calls['prior'] + calls['sent']
    per_model = {}
    for p in MODELS:
        labels = [got.get((it['item'], p), 'missing') for it in items]
        per_model[p] = {'model': frozen['models'][p], **{x: labels.count(x) for x in LABELS},
                        'unparsed': labels.count(None), 'no reply': labels.count('missing')}
    a, b = MODELS
    both = [it for it in items if got.get((it['item'], a)) in LABELS and got.get((it['item'], b)) in LABELS]
    la, lb = [got[(it['item'], a)] for it in both], [got[(it['item'], b)] for it in both]
    agree = agreement(la, lb, [it['doc'] for it in both])
    agreed = [it for it, x, z in zip(both, la, lb) if x == z and x != 'not_a_claim']
    y = np.array([got[(it['item'], a)] == 'grounds_not_given' for it in agreed])
    texts = [it['masked'] for it in agreed]
    X = _vectors(paths, agreed).astype(float)
    rows = ea.load(inner['paths'], inner['read']['dropped'])
    r = np.array([it['row'] for it in agreed], int)
    d, pos = rows['doc'][r], rows['pos'][r]
    area = rows['area'][d][:, None] == np.unique(rows['area'][d])[None, :]
    base = np.column_stack([np.log(rows['words'][r]), pos, pos ** 2, area])
    cues = ea.cue_scores(texts)
    dims = [d_ for _, d_ in ROWS.values()]
    markers = ea.marker_scores(texts, dims, LEXICON)
    dirs = ea.directions({'pairs': paths['pairs'], 'pair_vectors': str(Path(paths['pair_vectors']) / 'pair-vectors.npy'),
                          'pair_index': str(Path(paths['pair_vectors']) / 'pair-vectors.json')})
    score_rows = {}
    for j, (name, (kind, dim)) in enumerate(ROWS.items()):
        col = markers[:, j:j + 1]
        score_rows[name] = ((X @ dirs[dim])[:, None], col) if kind == 'direction' else (col, None)
    random_dirs = ed.random_directions(X.shape[1], ea.RANDOM_SEEDS * 2, SEED).T
    fits = esu.Fits(out / 'fits.json', file_sha(out / 'freeze.json'))
    reading = ep23(y, d, base, X, cues, score_rows, random_dirs, markers, keep=fits)
    result = {'freeze_sha256': file_sha(out / 'freeze.json'), 'calls': calls, 'per_model': per_model,
              'agreement': agree, 'expected_agreement': frozen['expected_agreement'], 'ep23': reading,
              'expected_readings': frozen['plan']['expected_readings'], 'held_vectors': int(X.shape[0]),
              'dims': int(X.shape[1])}
    result = ea._plain(json.loads(json.dumps(result, default=float)))
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    for k in ('out', 'anchor', 'support', 'converted', 'pairs', 'pair-vectors'):
        s.add_argument('--' + k, required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--out', required=True)
    f.add_argument('--prior-calls', type=int, required=True, help='calls made before the freeze (smoke calls)')
    for name in ('label', 'report'):
        sub.add_parser(name).add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'sample':
        got = sample(a.out, a.anchor, a.support, a.converted, a.pairs, a.pair_vectors)
        print(json.dumps({k: v for k, v in got.items() if k not in ('paths', 'definitions', 'inputs')}))
    elif a.cmd == 'freeze':
        got = freeze(a.out, a.prior_calls)
        print('frozen', got['frozen_at'], 'sha256', file_sha(Path(a.out) / 'freeze.json'),
              'expected agreement', json.dumps(got['expected_agreement']), 'rows read', got['plan']['rows_read'])
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    else:
        got = report(a.out)
        print(json.dumps({'calls': got['calls'], 'agreement': {k: got['agreement'][k] for k in
                                                                ('items', 'raw', 'raw_ci', 'kappa', 'kappa_ci')},
                          'reading': got['ep23']['reading']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
