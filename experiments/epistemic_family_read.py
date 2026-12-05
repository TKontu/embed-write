"""EP-34: does the citation family of the attribution frame mark attributed claims, or references? LLM-built figures.

Two D-019 trial readers (MiniMax-M3 and deepseek-v4-flash, both LLMs; nothing here is an expert judgment) read a seeded
sample of version-3 sentences, each with one sentence before and after, and answer one question. The sample holds
sentences marked on the frame by the citation family alone, and as blind controls sentences marked by the reporting-verb
family alone and sentences without any marker. The frozen ``RULE`` turns the reads into keep, drop or not decided. Beside
it, ``t1`` gives the frame's T1 raw figure as frozen in ep32 and with citation sentences taken out (figures beside the
frozen run, not a new verdict). Callers, in this order (its own command line; unwired by design, row EP-34)::

    python -m experiments.epistemic_family_read sample --out OUT --units UNITS
    python -m experiments.epistemic_family_read freeze --out OUT --prior-calls N
    python -m experiments.epistemic_family_read label  --out OUT     (resumable; never a second freeze)
    python -m experiments.epistemic_family_read t1     --out OUT --units UNITS --vectors VECTORS --ep17 EP17 --ep30 EP30
    python -m experiments.epistemic_family_read report --out OUT

``UNITS`` is the folder of the version-3 sentences, ``VECTORS`` their stored vectors, ``EP17`` and ``EP30`` the run folders
ep32 used. OUT is private and must be gitignored: the sample and the raw replies stay there. Memory: the sentences are
streamed (only numbers and family sets per sentence are held, plus the texts of the sampled rows and their neighbours);
vectors are memory-mapped through ``epistemic_run_v3.scores``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_critic as critic
from experiments import epistemic_markers as em
from experiments import epistemic_stats as es
from experiments import trial_provider as tp

SEED, SHARE, LEXICON = 7306, 0.10, 6
FRAME, CITATIONS, REPORTING = 'attribution_frame', 'citations', 'reporting_verbs'
SIZES = {'citations_only': 100, 'reporting_verbs_only': 30, 'unmarked': 30}
MAX_CALLS, ATTEMPTS, BACKOFF = 400, 3, 2.0  # BACKOFF: seconds times the attempt
MODELS = ('minimax', 'deepseek')
ANSWERS = ('yes', 'no', 'unsure')
FLOOR, CONTROL_HIGH, CONTROL_LOW, LEAST_AGREED = 0.70, 0.70, 0.30, 50
NOT_SEPARATE = 'not decided, readers do not separate'
TOO_FEW = 'not decided, fewer than 50 agreed citation items'
QUESTION = 'does the sentence attribute a claim to a source: yes / no / unsure'
PROMPT_VERSION = 1
PROMPT = '''You read one sentence from a document, shown with the sentence before and the sentence after it.
The sentence to judge is marked with >>> and <<<.

Question: does the sentence attribute a claim to a source: yes / no / unsure
- yes: the sentence presents a claim as coming from a source (a person, a study, a document, an organisation).
- no: it does not; for example it is a reference entry, a list of sources, a title, or the writer's own statement.
- unsure: you cannot tell.

Reply with exactly one word: yes, no or unsure.

{before}
>>> {sentence} <<<
{after}'''
RULE = {
    'agreed': 'an item both readers answer alike with yes or with no; rate = yes among agreed items of the group',
    'controls': f'reporting_verbs_only rate >= {CONTROL_HIGH} and unmarked rate <= {CONTROL_LOW}, else "{NOT_SEPARATE}" '
                'and nothing is recommended',
    'citations': f'if the controls separate: citations_only rate >= {FLOOR} with >= {LEAST_AGREED} agreed items -> keep '
                 f'the family; rate < {FLOOR} with >= {LEAST_AGREED} agreed -> recommend dropping it from the detector set; '
                 f'fewer than {LEAST_AGREED} agreed -> "{TOO_FEW}"',
    'floor': FLOOR, 'control_high': CONTROL_HIGH, 'control_low': CONTROL_LOW, 'least_agreed': LEAST_AGREED}
EXPECTED = {
    'citations_only': 0.40, 'reporting_verbs_only': 0.75, 'unmarked': 0.10, 'raw_agreement': 0.80, 'kappa': 0.60,
    'recommendation': 'drop',
    'reason': 'Audit 3 (Claude evaluator) read 12 of 30 citation-only, 22 of 30 reporting-verb and 2 of 20 unmarked '
              'sentences as attribution; two LLM readers on a yes/no question usually agree on four in five.'}
REMOVAL_PLAN = {
    'a_frozen': 'frame high marked group (lexicon 6) against the EP-27 frozen reference on the ep21 frame direction, inside '
                'documents, bootstrap draws and seed of epistemic_rivals.RULE: must reproduce 0.759 (ep32)',
    'b_without_citation_only': 'as (a), sentences whose only frame family is citations taken out of the marked group',
    'c_without_any_citation': 'as (a), every sentence with a citation-family hit taken out of the marked group',
    'note': 'figures beside the frozen ep32 run, not a new verdict; reference, lexicon, pairs and rule unchanged; '
            'no T2 re-run'}
DEFINITIONS = {
    'population': 'kept version-3 sentences (first occurrence of the text). citations_only: on the frame\'s high marked '
                  'group and the citation family is its only frame family; reporting_verbs_only: the same for reporting '
                  'verbs; unmarked: no lexicon-6 match on any of the six dimensions and no wide-family word.',
    'draw': f'per group, seed {SEED}: one seeded permutation (epistemic_critic.draw), a row skipped when its document '
            f'already holds {SHARE:.0%} of the group size',
    'context': 'the sentence before and after in the sentence file, when of the same document; else empty',
    'order': f'items of all groups shuffled together, seed {SEED}, numbered i000.. after shuffling; the group is never sent'}


def file_sha(path) -> str:
    return ec.sha256(path)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- sample -----------------------------------------------------------------------------------------

def frame_families(text: str) -> frozenset:
    return frozenset(m['family'] for m in em.matches(text, LEXICON) if m['dimension'] == FRAME)


def group_of(families: frozenset, frame_high: bool, any_marker: bool):
    """The sample group of one kept sentence, or None."""
    if frame_high and families == {CITATIONS}:
        return 'citations_only'
    if frame_high and families == {REPORTING}:
        return 'reporting_verbs_only'
    if not any_marker:
        return 'unmarked'
    return None


def pick(groups, doc, sizes=SIZES, share=SHARE, seed=SEED) -> dict:
    """{group: sorted rows}; ``groups``: group name or None per row."""
    groups, doc = np.asarray(groups, dtype=object), np.asarray(doc)
    out = {}
    for name, size in sizes.items():
        rows = np.flatnonzero(groups == name)
        out[name] = critic.draw(rows, doc[rows], size, share, seed)
    return out


def make_items(units_file, chosen: dict, seed=SEED) -> list[dict]:
    """Items with one sentence of context on each side, shuffled together and numbered after shuffling."""
    group = {int(r): g for g, rows in chosen.items() for r in rows}
    want = {r + k for r in group for k in (-1, 0, 1)}
    held = {i: (u['doc'], u['text']) for i, u in enumerate(ec.read_jsonl(units_file)) if i in want}

    def near(r, k):
        x = held.get(r + k)
        return x[1] if x and x[0] == held[r][0] else ''
    items = [{'row': r, 'doc': int(held[r][0]), 'group': g, 'before': near(r, -1), 'sentence': held[r][1],
              'after': near(r, 1)} for r, g in sorted(group.items())]
    order = np.random.default_rng(seed).permutation(len(items))
    return [{'item': f'i{k:03d}', **items[j]} for k, j in enumerate(order)]


def prompt(item) -> str:
    return PROMPT.format(before=item['before'], sentence=item['sentence'], after=item['after'])


def sample(out, units) -> dict:
    out, units = Path(out), Path(units)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the sample is fixed')
    out.mkdir(parents=True, exist_ok=True)
    from experiments import epistemic_dims as dims  # heavy import, only for the corpus pass
    nums = dims.load_numbers(units, (LEXICON,))
    keep = nums['keep']
    counts = nums['counts'][LEXICON]
    high = np.zeros(len(keep), bool)
    high[keep] = dims.axes_of(nums, LEXICON)[FRAME]['high']
    any_marker = (counts.sum(axis=(0, 2)) > 0) | nums['wide'][LEXICON].any(axis=1)
    groups = np.full(len(keep), None, dtype=object)
    family_counts = {'citations_any': 0, 'citations_only': 0, 'frame_high': int(high.sum())}
    for i, u in enumerate(ec.read_jsonl(units / f'units-{dims.UNIT}.jsonl')):
        if keep[i]:
            fam = frame_families(u['text'])
            groups[i] = group_of(fam, bool(high[i]), bool(any_marker[i]))
            family_counts['citations_any'] += bool(high[i] and CITATIONS in fam)
    pop = {g: int((groups == g).sum()) for g in SIZES}
    family_counts['citations_only'] = pop['citations_only']
    chosen = pick(groups, nums['doc'])
    items = make_items(units / f'units-{dims.UNIT}.jsonl', chosen)
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    record = {'sample_sha256': file_sha(out / 'sample.jsonl'), 'seed': SEED, 'sizes': SIZES, 'share': SHARE,
              'lexicon': LEXICON, 'population': pop, 'frame_counts': family_counts,
              'documents': {g: int(len(np.unique(nums['doc'][r]))) for g, r in chosen.items()},
              'largest_per_document': {g: int(np.bincount(nums['doc'][r]).max()) for g, r in chosen.items()},
              'inputs': {'units-sentence.jsonl': file_sha(units / f'units-{dims.UNIT}.jsonl'),
                         'units.json': file_sha(units / 'units.json'), 'lexicon': file_sha(em.LEXICON)},
              'definitions': DEFINITIONS}
    (out / 'sample.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


# --- freeze -----------------------------------------------------------------------------------------

def freeze(out, prior_calls: int) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume label, never a second freeze')
    if (out / 'labels.jsonl').exists():
        raise SystemExit('refused: labels exist without a freeze')
    meta = json.loads((out / 'sample.json').read_text())
    if file_sha(out / 'sample.jsonl') != meta['sample_sha256']:
        raise SystemExit('refused: sample.jsonl differs from sample.json')
    record = {'sample_sha256': meta['sample_sha256'], 'sample': {k: v for k, v in meta.items() if k != 'sample_sha256'},
              'question': QUESTION, 'prompt': PROMPT, 'prompt_version': PROMPT_VERSION, 'prompt_sha256': _sha(PROMPT),
              'models': {p: tp.PROVIDERS[p][2] for p in MODELS}, 'temperature': 0, 'answers': list(ANSWERS),
              'max_calls': MAX_CALLS, 'attempts_per_item': ATTEMPTS, 'prior_calls': prior_calls,
              'rule': RULE, 'expected': EXPECTED, 'removal_plan': REMOVAL_PLAN, 'seed': SEED,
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

_ANSWER = re.compile(r'\b(yes|no|unsure)\b')


def parse(reply: str):
    found = set(_ANSWER.findall(reply.lower()))
    return found.pop() if len(found) == 1 else None


_log = critic._log  # append-only JSON lines; a torn last line is skipped


def read_labels(path, prompt_hash) -> dict:
    """(item, provider) -> answer or None (unparsed)."""
    return {(r['item'], r['provider']): r['label'] for r in _log(path)
            if r.get('event') == 'reply' and r.get('prompt_sha256') == prompt_hash}


def label_items(items, models, log_path, prompt_hash, max_calls=MAX_CALLS, prior_calls=0, attempts=ATTEMPTS) -> dict:
    """One answered call per item and model, in item order; every attempt counts towards ``max_calls``.

    A ``sent`` line is written before each call, so a call cut off by a stop still counts. No prompt text is logged."""
    done = read_labels(log_path, prompt_hash)
    state = {'calls': prior_calls + sum(1 for r in _log(log_path) if r.get('event') == 'sent'),
             'new': 0, 'failed': 0, 'cap': False}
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
                    write({'event': 'sent', 'item': item['item'], 'provider': provider, 'attempt': attempt,
                           'prompt_sha256': prompt_hash})
                    t = time.time()
                    try:
                        reply = model(prompt(item), temperature=0)
                    except tp.TrialProviderError as exc:
                        write({'event': 'error', 'item': item['item'], 'provider': provider, 'attempt': attempt,
                               'error': str(exc), 'prompt_sha256': prompt_hash})
                        if not exc.retryable:
                            state['failed'] += 1
                            break
                        if attempt == attempts:
                            state['failed'] += 1
                        else:
                            time.sleep(BACKOFF * attempt)
                        continue
                    write({'event': 'reply', 'item': item['item'], 'provider': provider, 'model': model.model_id,
                           'attempt': attempt, 'label': parse(reply), 'reply': reply, 'seconds': round(time.time() - t, 2),
                           'meta': getattr(model, 'last_reply_meta', None), 'prompt_sha256': prompt_hash})
                    break
                if state['cap']:
                    break
            if state['cap']:
                break
    return {'calls': state['calls'], 'new_calls': state['new'], 'failed': state['failed'],
            'stopped_at_cap': state['cap'], 'answered': len(read_labels(log_path, prompt_hash))}


def label(out) -> dict:
    frozen = check_frozen(out)
    items = list(ec.read_jsonl(Path(out) / 'sample.jsonl'))
    models = {p: tp.cloud_model(p) for p in MODELS}
    return label_items(items, models, Path(out) / 'labels.jsonl', frozen['prompt_sha256'], frozen['max_calls'],
                       frozen['prior_calls'], frozen['attempts_per_item'])


# --- report -----------------------------------------------------------------------------------------

def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == x).mean() * (b == x).mean()) for x in ANSWERS)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def summarise(items, got) -> dict:
    """Per group and model the answers; agreement and kappa on items both answer; agreed rate per group."""
    a, b = MODELS
    groups = {}
    for g in dict.fromkeys(it['group'] for it in items):
        mine = [it for it in items if it['group'] == g]
        row = {'items': len(mine)}
        for p in MODELS:
            labels = [got.get((it['item'], p), 'missing') for it in mine]
            row[p] = {**{x: labels.count(x) for x in ANSWERS}, 'unparsed': labels.count(None),
                      'no reply': labels.count('missing')}
        agreed = [got[(it['item'], a)] for it in mine
                  if got.get((it['item'], a)) in ('yes', 'no') and got.get((it['item'], a)) == got.get((it['item'], b))]
        row['agreed'], row['agreed_yes'] = len(agreed), agreed.count('yes')
        row['rate'] = agreed.count('yes') / len(agreed) if agreed else None
        groups[g] = row
    both = [it for it in items if got.get((it['item'], a)) in ANSWERS and got.get((it['item'], b)) in ANSWERS]
    la, lb = [got[(it['item'], a)] for it in both], [got[(it['item'], b)] for it in both]
    agreement = {'items': len(both), 'raw': float(np.mean([x == y for x, y in zip(la, lb)])) if both else None,
                 'kappa': kappa(la, lb) if both else None,
                 'table': {x: {y: sum(1 for p, q in zip(la, lb) if (p, q) == (x, y)) for y in ANSWERS} for x in ANSWERS}}
    if both:
        d = np.unique([it['doc'] for it in both], return_inverse=True)[1]
        by = [np.flatnonzero(d == k) for k in range(d.max() + 1)]
        raw, kap = [], []
        A, B = np.array(la), np.array(lb)
        for row in es.document_draws(len(by), 1000, SEED):
            at = np.concatenate([by[k] for k in row])
            raw.append((A[at] == B[at]).mean())
            kap.append(kappa(A[at], B[at]))
        agreement['raw_ci'], agreement['kappa_ci'] = es.interval(np.array(raw)), es.interval(np.array(kap))
    return {'groups': groups, 'agreement': agreement}


def decide(summary) -> dict:
    """The frozen ``RULE``."""
    g = summary['groups']
    rep, unm, cit = (g.get(k, {}) for k in ('reporting_verbs_only', 'unmarked', 'citations_only'))
    separate = (rep.get('rate') is not None and rep['rate'] >= CONTROL_HIGH and unm.get('rate') is not None
                and unm['rate'] <= CONTROL_LOW)
    if not separate:
        return {'controls_separate': False, 'reading': NOT_SEPARATE, 'recommendation': None}
    if cit.get('agreed', 0) < LEAST_AGREED:
        return {'controls_separate': True, 'reading': TOO_FEW, 'recommendation': None}
    keep = cit['rate'] >= FLOOR
    return {'controls_separate': True, 'recommendation': 'keep' if keep else 'drop',
            'reading': ('keep the family' if keep else 'recommend dropping the family from the detector set')
            + f": citation rate {cit['rate']:.3f} on {cit['agreed']} agreed items against {FLOOR}"}


def report(out) -> dict:
    out = Path(out)
    frozen = check_frozen(out)
    items = list(ec.read_jsonl(out / 'sample.jsonl'))
    got = read_labels(out / 'labels.jsonl', frozen['prompt_sha256'])
    log = list(_log(out / 'labels.jsonl'))
    calls = {'prior': frozen['prior_calls'], 'sent': sum(r.get('event') == 'sent' for r in log),
             'errors': sum(r.get('event') == 'error' for r in log), 'replies': sum(r.get('event') == 'reply' for r in log)}
    calls['total'] = calls['prior'] + calls['sent']
    summary = summarise(items, got)
    result = {'freeze_sha256': file_sha(out / 'freeze.json'), 'calls': calls, **summary, 'decision': decide(summary),
              'expected': frozen['expected']}
    if (out / 't1.json').exists():
        result['t1'] = json.loads((out / 't1.json').read_text())
    result = json.loads(json.dumps(result, default=float))
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


# --- T1 beside the frozen run -----------------------------------------------------------------------

def t1_figures(score, group, reference, doc, draws, citation_only, citation_any) -> dict:
    """T1 raw (``es.within_auc`` as in ``epistemic_rivals.t1_table``) for the three groups of ``REMOVAL_PLAN``."""
    out = {}
    for name, g in (('a_frozen', group), ('b_without_citation_only', group & ~citation_only),
                    ('c_without_any_citation', group & ~citation_any)):
        value, boot = es.within_auc(score, g, reference, doc, draws)
        out[name] = {'auc': float(value), 'ci': list(es.interval(boot)), 'n': int(g.sum())}
    return out


def t1(out, units, vectors, ep17, ep30) -> dict:
    """The setup of ``epistemic_rivals.run`` for the frame (imported functions, unchanged), then ``t1_figures``."""
    from experiments import epistemic_dims as dims
    from experiments import epistemic_distinct as distinct
    from experiments import epistemic_pairs as ep
    from experiments import epistemic_rivals as er
    from experiments import epistemic_run_v3 as rv
    units = Path(units)
    nums = dims.load_numbers(units, (dims.LEXICON,))
    keep = nums['keep']
    axes = dims.axes_of(nums, dims.LEXICON)
    marks = {d: {k: axes[d][k] for k in ('high', 'low', 'marked', 'free')} for d in dims.JUDGED}
    marks[ep.GENERAL]['free'] = ~axes[ep.GENERAL]['marked']
    past = nums['wide'][dims.LEXICON][keep, dims.DIMS.index(ep.GENERAL)]
    features = {'past auxiliary': past, 'negation': distinct.negation(units, keep)}
    doc, words = nums['doc'][keep], nums['words'][keep]
    reference = distinct.variant_inputs('frozen', {'scores': {}, 'marks': marks, 'features': features, 'doc': doc,
                                                   'words': words})['reference']
    fams = [frame_families(u['text']) for i, u in enumerate(ec.read_jsonl(units / f'units-{dims.UNIT}.jsonl')) if keep[i]]
    only = np.array([f == {CITATIONS} for f in fams])
    any_ = np.array([CITATIONS in f for f in fams])
    frozen30 = json.loads((Path(ep30) / 'freeze.json').read_text())
    draws = es.document_draws(frozen30['units']['documents'], er.RULE['draws'], er.RULE['seed'])
    sc = rv.scores(vectors, dims.UNIT, rv.directions(ep17, {'length': True}, (ep.FRAME,)),
                   frozen30['vector_marks'][dims.UNIT]['model_sha256'], frozen30['pair_vectors_model'])[ep.FRAME][keep]
    group = marks[ep.FRAME]['high']
    result = {'figures': t1_figures(sc, group, reference, doc, draws, only & group, any_ & group),
              'n_reference': int(reference.sum()), 'plan': REMOVAL_PLAN,
              'inputs': {'units-sentence.jsonl': file_sha(units / f'units-{dims.UNIT}.jsonl'),
                         'vectors-sentence.npy': file_sha(Path(vectors) / f'vectors-{dims.UNIT}.npy'),
                         'ep17 pair-vectors.npy': file_sha(Path(ep17) / 'pair-vectors.npy'),
                         'ep30 freeze.json': file_sha(Path(ep30) / 'freeze.json')}}
    result['reproduces_ep32'] = round(result['figures']['a_frozen']['auc'], 3) == 0.759
    (Path(out) / 't1.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--out', required=True)
    s.add_argument('--units', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--out', required=True)
    f.add_argument('--prior-calls', type=int, required=True, help='calls made before the freeze (smoke calls)')
    t = sub.add_parser('t1')
    for k in ('out', 'units', 'vectors', 'ep17', 'ep30'):
        t.add_argument('--' + k, required=True)
    for name in ('label', 'report'):
        sub.add_parser(name).add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'sample':
        got = sample(a.out, a.units)
        print(json.dumps({k: got[k] for k in ('sample_sha256', 'population', 'frame_counts', 'documents',
                                              'largest_per_document')}))
    elif a.cmd == 'freeze':
        got = freeze(a.out, a.prior_calls)
        print('frozen', got['frozen_at'], 'sha256', file_sha(Path(a.out) / 'freeze.json'), 'sample', got['sample_sha256'],
              'expected', json.dumps(got['expected']), 'rule', json.dumps(got['rule']))
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    elif a.cmd == 't1':
        got = t1(a.out, a.units, a.vectors, a.ep17, a.ep30)
        print(json.dumps({'figures': got['figures'], 'reproduces_ep32': got['reproduces_ep32']}))
    else:
        got = report(a.out)
        print(json.dumps({k: got[k] for k in ('calls', 'groups', 'agreement', 'decision')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
