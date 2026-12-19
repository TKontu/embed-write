"""MV-128 (D-135): one candidate mark, ``states_own_conclusion``, read once by two readers beside two present marks.

Caller: its own command line (unwired in product code by design; nothing is trained on the mark before the operator's
decision, D-135 item 6)::

    python -m experiments.d135_own_conclusion freeze | verify-freeze                            (Step 1, no request)
    python -m experiments.d135_own_conclusion ready                                             (Step 2, first)
    python -m experiments.d135_own_conclusion read --reader gemma --model "$GQ_MODEL"           (Step 2)
    python -m experiments.d135_own_conclusion score                                             (Step 2, once)

The sentences, stretches and chunks are round 1's of MV-127, by hash and in place; nothing is drawn. The reader, its
journal, the kappa and the bootstrap are MV-127's, imported and not changed. ``decide`` is the one rule: every condition
holds and the mark is shown to the operator as a candidate, or the scheme is frozen without it. One attempt, no repair.
LLM-built and provisional: no expert or operator judgment is in it. ``test_half`` is refused by document id.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d132_definition_round as d132
from experiments import moves_reader_budget as budget

DEFAULT_OUT = d132.MOVES / 'mv128-r313'
DEFAULT_RECORD = d132.REPO / 'experiments' / 'preregistration' / 'd135_own_conclusion.json'
SAMPLE, SAMPLE_SHA256 = 'round-1.jsonl', d132.HELD_SHA256['round-1.jsonl']
SEED = dict(order=128001, bootstrap=128002)
CARD = dict(gemma='c2', qwen='c0')  # D-142: a reader is claimed on a named card and stays on it
STAGES = ('check', 'main')  # the rule check first
VIEW = {'doc': 'd', 'section': 's', 'heading': 'Invented', 'paragraphs': [
    {'text': 'The valve opened. It closed later.', 'frame': ['The valve opened.', 'It closed later.']}]}

# --- the three marks ----------------------------------------------------------------------------------------------

CANDIDATE, PRESENT = 'states_own_conclusion', ('evaluative', 'causal_or_explanatory')
OWN_CONCLUSION = {  # D-135 item 2 in the form of the present marks; no boundary rules, because D-135 decides none
    'name': CANDIDATE,
    'definition': (
        'States something the author inferred, interpreted or argues for, beyond what was directly measured, recorded or '
        'cited. A hedged conclusion ("may", "suggests", "probably") is yes.'),
    'test': 'Does the sentence assert a conclusion of this author that a reader could accept the data and still dispute?',
    'no': (
        'Do NOT mark yes for a bare recommendation ("we recommend", "should"), a conclusion that belongs to a cited source '
        '("Smith (2020) concludes"), a measured or computed value ("the mean was 4.1 mm"), or a description of method ("we '
        'dried the samples").'),
    'yes_line': True,
    'examples': [
        v3._ex('The gaps in the ledger point to a second bookkeeper rather than to lost pages.', 'syn-mv128-1'),
        v3._ex('What looks like a decline in trade was really a move of trade to the smaller ports.', 'syn-mv128-2'),
        v3._ex('The flood marks may record two separate storms and not one long one.', 'syn-mv128-3')],
    'near_misses': [
        v3._nm('The harbour board should dredge the channel before the autumn storms.', 'Bare recommendation -> no.'),
        v3._nm('Okafor (2015) concludes that the channel silted up within one generation.',
               'The conclusion belongs to a cited source -> no.'),
        v3._nm('The channel was 4.2 m deep on average, 1.9 m less than in the first survey.',
               'Measured and computed values -> no.'),
        v3._nm('We dated the quay timbers by counting their growth rings.', 'Description of method -> no.')],
}


def marks() -> dict[str, dict]:
    """The candidate, and the two present marks word for word as in v3."""
    return {CANDIDATE: OWN_CONCLUSION, **{m['name']: m for m in d132.seven_marks() if m['name'] in PRESENT}}


# Synthetic sentences, half yes and half no; the no half shows the four no cases of D-135. None stands in a prompt.
CHECK = tuple(dict(yes=yes, kind=kind, text=text) for yes, kind, texts in (
    (True, 'plain conclusion', (
        'The two scribes must have worked from the same lost copy.',
        'The drop in night calls shows that the owls had already left the valley.',
        'Taken together, the pollen and the charcoal tell of farming long before the first village.',
        'The silence of the guild on wages was a deliberate choice, not an oversight.',
        'This pattern of repairs means that the bridge was never meant to last.',
        'The real dividing line in the town ran between tenants and owners, not between trades.')),
    (True, 'hedged conclusion', (
        'The shift in glaze colour probably reflects a new source of clay.',
        'It seems that the second kiln was built for bricks and not for pots.',
        'The late nests might be second attempts by pairs that had lost their first brood.',
        'These answers suggest that drivers trust the signs more than their own eyes.',
        'Perhaps the letters in the third box were never sent at all.',
        'The uneven wear could mean that the stairs were climbed far more often than descended.')),
    (False, 'bare recommendation', (
        'Growers should rinse the trays before each new sowing.',
        'We recommend that the archive keep two copies of every map.',
        'Later surveys ought to count the nests in both spring and autumn.')),
    (False, 'conclusion of a cited source', (
        'Lindqvist (2009) argues that the monastery was abandoned because of debt.',
        'According to Moreau and Adeyemi (2017), the dialect spread along the river trade.',
        'Earlier authors concluded that the bell was cast abroad [12].')),
    (False, 'measured or computed value', (
        'The mean germination rate was 64 % in the shaded trays.',
        'Between the two counts, the number of nests fell from 212 to 148.',
        'The correlation between rainfall and yield was 0.42 over eleven seasons.')),
    (False, 'description of method', (
        'We counted the calls from a hide at the edge of the marsh.',
        'Each shard was washed, weighed and sorted by the colour of its glaze.',
        'The interviews were transcribed and coded by two members of the team.')),
) for text in texts)


def check_rows() -> list[dict]:
    return [{'doc': f'own-{k:02d}', 'section': 'sentence', 'area': 'synthetic', 'use': 'main', 'heading': None,
             'paragraphs': [{'text': x['text'], 'frame': [x['text']]}], 'stretch': [0, 1], 'source': 'synthetic'}
            for k, x in enumerate(CHECK)]


def check_share(answers) -> dict:
    """Share right for one reader; no answer is wrong."""
    wrong = [x['kind'] for x, a in zip(CHECK, answers, strict=True) if int(a) != int(x['yes'])]
    good = len(CHECK) - len(wrong)
    return dict(right=good, of=len(CHECK), share=good / len(CHECK), wrong_by_kind={k: wrong.count(k) for k in sorted(set(wrong))})


# --- the one rule -------------------------------------------------------------------------------------------------

BAR = {  # figure -> its bar and the values it can have
    'answered': dict(least=0.95, range=[0, 1]),
    **{f'repeat_{who}_{m}': dict(least=0.90, range=[0, 1]) for who in d132.READERS for m in (CANDIDATE, *PRESENT)},
    **{f'repeat_answered_{who}_{m}': dict(least=0.95, range=[0, 1])  # D-143
       for who in d132.READERS for m in (CANDIDATE, *PRESENT)},
    'kappa': dict(least=0.60, range=[-1, 1]), 'low': dict(least=0.50, range=[-1, 1]),
    'agreed_yes': dict(least=0.03, range=[0, 1]),
    **{f'check_{who}': dict(least=0.85, range=[0, 1]) for who in d132.READERS},
    **{f'share_{m}': dict(below=0.80, range=[0, 1]) for m in PRESENT},
    **{f'kappa_{m}': dict(below=0.60, range=[-1, 1]) for m in PRESENT}}
VALIDITY = tuple(k for k in BAR if k == 'answered' or k.startswith('repeat_'))


def _holds(name: str, x) -> bool:
    """A figure that is missing, undefined, no number or outside its possible range does not hold."""
    bar = BAR[name]
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return False
    return bar['range'][0] <= x <= bar['range'][1] and (x >= bar['least'] if 'least' in bar else x < bar['below'])


def decide(facts: dict) -> dict:
    """D-135 items 4 and 5, pure: the mark is shown only if every condition holds; every other input ends without it. An
    invalid reading names only its own cause."""
    failed = [k for k in VALIDITY if not _holds(k, facts.get(k))]
    measured = not failed
    if measured:
        failed = [k for k in BAR if not _holds(k, facts.get(k))]
    return dict(outcome='scheme_frozen_without_it' if failed else 'shown_to_the_operator_as_a_candidate', measured=measured,
                failed=failed)


# --- the sentences and the jobs -----------------------------------------------------------------------------------

def sample_rows(mv127: Path = d132.DEFAULT_OUT) -> list[dict]:
    """Round 1's rows of MV-127, in place. Any other bytes are refused."""
    path = Path(mv127) / SAMPLE
    if not path.is_file() or d132._sha(path.read_bytes()) != SAMPLE_SHA256:
        raise SystemExit(f'refused: {SAMPLE} of MV-127 is missing or differs from its freeze')
    return d132.load_rows(path)


def build_jobs(stage: str, rows: list[dict]) -> list[dict]:
    """One job a request, the same list for both readers. ``check``: the candidate on each sentence. ``main``: the three
    marks on MV-127's own chunks, in an order drawn by seed and balanced over all six; the tenth of the chunks that MV-127
    reads twice is read twice here too."""
    if stage == 'check':
        return [dict(job_key=f'first:{k}:{CANDIDATE}', stage='first', unit=k, task=CANDIDATE, row=k, chunk=[0, 1])
                for k in range(len(rows))]
    places = list(dict.fromkeys((j['stage'], j['unit'], j['row'], *j['chunk']) for j in d132.build_jobs('round1', rows)))
    orders, n = list(itertools.permutations((CANDIDATE, *PRESENT))), sum(p[0] == 'first' for p in places)
    which = np.random.default_rng(SEED['order']).permutation(np.arange(n) % len(orders))
    return [dict(job_key=f'{pas}:{unit}:{task}', stage=pas, unit=unit, task=task, row=row, chunk=[a, b])
            for pas, unit, row, a, b in places for task in orders[which[unit]]]


# --- Step 2: the readers ------------------------------------------------------------------------------------------

def _reader(sample: Path):
    """A private copy of MV-127's module that reads our two stages: its journal, its three attempts, its fallback in parts,
    its check of the model and the lease. The module other rows import is not touched."""
    m = budget._private_module(d132)
    m.STAGE_FILE = dict(check='check.jsonl', main=str(Path(sample).resolve()))
    m.MARK_TASKS, m.mark_texts = (CANDIDATE, *PRESENT), marks
    m.build_jobs = lambda stage, rows, best=None: build_jobs(stage, rows)
    return m


def round_1_ended(mv127: Path = d132.DEFAULT_OUT) -> bool:
    """Whether MV-127 can send no more requests of round 1: a valid score, a score after a repair, or an end without one."""
    mv127 = Path(mv127)
    if any((mv127 / n).is_file() for n in ('results-round-1.json', 'invalid-round-1-after-repair.json')):
        return True
    path = mv127 / 'invalid-round-1.json'
    return path.is_file() and d132._load(path)['decision']['status'] == 'not_measured'


def read(out: Path, sample: Path, reader: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """Every open request of one reader, the rule check first. Resumable, on the same card only (D-142 item 2)."""
    for stage in STAGES:
        path = d132._journal_path(out, stage, reader)
        jobs, heads = d132.load_journal(path)
        other = {r['model'] for r in (*jobs.values(), *heads)} - {model}
        if other:
            raise SystemExit(f'refused: {path.name} names {sorted(other)}, not {model}; a reader stays on its card')
    m = _reader(sample)
    return [m.read_stage(out, stage, reader, model, {}, client=client, pause=pause) for stage in STAGES]


# --- Step 2: the score --------------------------------------------------------------------------------------------

def _real(x):
    return float(x) if math.isfinite(x) else None


def _kappa(sample, name: str, weights, keep=None) -> dict:
    """Kappa of two yes/no columns over the sentences that have both, whole documents drawn again. ``low`` is None if one
    draw has no kappa."""
    per_doc = sample.confusion(name, keep)
    c = per_doc.sum(0)
    boot = d132.kappas((weights @ per_doc.reshape(len(per_doc), 81)).reshape(-1, 9, 9))[0]
    return dict(kappa=_real(d132.kappas(c)[0]), low=_real(np.percentile(boot, 2.5)) if np.isfinite(boot).all() else None,
                ci95=d132._ci(boot), sentences=int(c.sum()), both_yes=int(c[1, 1]), only_first=int(c[1, 0]),
                only_second=int(c[0, 1]))


def _scope(sample, weights, keep) -> dict:
    """All figures of one scope. Every one counts only sentences that both readers answered with yes or no for all three
    marks. A mark is agreed where both readers gave it the same answer."""
    inside = sample.complete & keep
    agreed = {m: np.where(inside & (g == q), g, -1) for m, (g, q) in sample.roles.items()}
    own, n, against = agreed[CANDIDATE] == 1, int(inside.sum()), {}
    docs = sample.doc_names[sample.doc]
    for m in PRESENT:
        also = int((own & (agreed[m] == 1)).sum())
        pair = d132.Sample(docs, sample.source, {'x': (agreed[CANDIDATE], agreed[m])})
        strict = d132.Sample(docs, sample.source, {'x': tuple(np.where(inside, x == 1, -1).astype(int) for x in (
            agreed[CANDIDATE], agreed[m]))})
        against[m] = dict(agreed_yes=int(own.sum()), also=also, share=also / int(own.sum()) if own.any() else None,
                          **_kappa(pair, 'x', weights),
                          kappa_where_a_disagreement_counts_as_no=_kappa(strict, 'x', weights)['kappa'])  # decides nothing
    return dict(sentences=n, agreed_yes=int(own.sum()), agreed_yes_share=int(own.sum()) / n if n else None,
                marks={m: _kappa(sample, m, weights, keep) for m in sample.roles}, against=against)


def _roles_beside(mv127: Path, rows: list[dict], units: list[int], own, complete) -> dict:
    """How the agreed yes fall over the roles both readers gave in MV-127's round 1, for each of its wordings. Counts only,
    deciding nothing. Nothing is shown of a round 1 that was not valid (D-140 item 6)."""
    if not (Path(mv127) / 'results-round-1.json').is_file():
        return dict(reason='round 1 of MV-127 has no valid score')
    first = {who: d132.load_answers(mv127, ('round1',), who, rows)[0] for who in d132.READERS}
    out, finding = {}, d132.NAMES.index(d132.FINDING)
    for arm in 'PMC':
        g, q = (np.array([x for u in units for x in first[who][u][arm]]) for who in d132.READERS)
        role = np.where((g == q) & (g >= 0), g, -1)
        here = complete & (role == finding)
        by = {name: int((own & (role == k)).sum()) for k, name in enumerate(d132.NAMES)}
        out[arm] = dict(agreed_yes=int(own.sum()), by_role=by, readers_differ_or_no_answer=int((own & (role < 0)).sum()),
                        share_of_agreed_yes_in_finding=by[d132.FINDING] / int(own.sum()) if own.any() else None,
                        share_of_finding_sentences=int((own & here).sum()) / int(here.sum()) if here.any() else None)
    return out


def score(out: Path, mv127: Path = d132.DEFAULT_OUT, *, draws: int = d132.DRAWS, seed: int = SEED['bootstrap']) -> dict:
    """The one evaluation, then ``decide``. Counts and figures only. Of an invalid reading only the answered and the
    repeated shares, before any agreement is computed."""
    path = Path(mv127) / SAMPLE
    m, rows = _reader(path), d132.load_rows(path)
    jobs = {j['unit']: j for j in build_jobs('main', rows)}
    units = sorted(jobs)
    got = {who: m.load_answers(out, ('main',), who, rows) for who in d132.READERS}
    checked = {who: m.load_answers(out, ('check',), who, check_rows())[0] for who in d132.READERS}
    where = [rows[jobs[u]['row']] for u in units for _ in range(*jobs[u]['chunk'])]
    sample = d132.Sample([r['doc'] for r in where], [r['source'] for r in where], {
        name: tuple(np.array([x for u in units for x in got[who][0][u][name]], dtype=int) for who in d132.READERS)
        for name in (CANDIDATE, *PRESENT)})
    repeat = {}
    for who, (first, again) in got.items():
        repeat[who] = {}
        for name in (CANDIDATE, *PRESENT):
            pairs = [(x, y) for u, its in again.items() for x, y in zip(first[u][name], its[name]) if x >= 0 and y >= 0]
            of = sum(len(its[name]) for its in again.values())
            repeat[who][name] = dict(sentences=len(pairs), of=of, answered=len(pairs) / of if of else None,
                                     share=sum(x == y for x, y in pairs) / len(pairs) if pairs else None)
    facts = {'answered': sample.coverage,
             **{f'repeat_{who}_{name}': x['share'] for who, its in repeat.items() for name, x in its.items()},
             **{f'repeat_answered_{who}_{name}': x['answered'] for who, its in repeat.items() for name, x in its.items()}}
    head = dict(row='MV-128', basis='Two local language models; no expert or operator judgment.', answered=sample.coverage,
                repeated=repeat)
    decision = decide(facts)
    if not decision['measured']:
        return dict(head, valid=False, decision=decision)

    weights = sample.weights(draws, seed)
    scopes = {name: _scope(sample, weights, keep) for name, keep in (
        ('pooled', np.ones(len(where), bool)), ('private', sample.source == 'private'), ('public', sample.source != 'private'))}
    check = {who: check_share([its[k][CANDIDATE][0] for k in range(len(CHECK))]) for who, its in checked.items()}
    pooled = scopes['pooled']
    facts |= {'kappa': pooled['marks'][CANDIDATE]['kappa'], 'low': pooled['marks'][CANDIDATE]['low'],
              'agreed_yes': pooled['agreed_yes_share'], **{f'check_{who}': x['share'] for who, x in check.items()},
              **{f'share_{name}': x['share'] for name, x in pooled['against'].items()},
              **{f'kappa_{name}': x['kappa'] for name, x in pooled['against'].items()}}
    own = sample.complete & np.logical_and.reduce([x == 1 for x in sample.roles[CANDIDATE]])
    return dict(head, valid=True, decision=decide(facts), facts=facts, check=check, scopes=scopes,
                split_requests=m.split_requests(out, 'main', rows)[0],
                roles_beside=_roles_beside(mv127, rows, units, own, sample.complete))


# --- Step 1: the freeze -------------------------------------------------------------------------------------------

def files() -> dict[str, bytes]:
    return {'marks.json': d132._json_bytes(marks()), 'check.jsonl': d132.row_bytes(check_rows())}


def wording_hashes() -> dict[str, str]:
    """Digest of each finished prompt on one invented section, and of the check."""
    return {**{f'mark {name}': d132._sha(v3.build_mark_prompt(VIEW, (0, 2), m).encode()) for name, m in marks().items()},
            'check': d132._sha(d132._json_bytes(CHECK))}


def code_hashes() -> dict[str, str]:
    """Everything MV-127 pins, its own module among it, and this file."""
    return {**d132.code_hashes(), 'experiments/d135_own_conclusion.py': d132._sha(Path(__file__).read_bytes()),
            'experiments/moves_reader_budget.py': d132._sha(Path(budget.__file__).read_bytes())}


def _frozen(rows: list[dict]) -> dict:
    """What ``verify-freeze`` computes again from the code and the sample."""
    jobs = {'check': build_jobs('check', check_rows()), 'main': build_jobs('main', rows)}
    return {'bar': BAR, 'seeds': SEED, 'bootstrap_draws': d132.DRAWS, 'population': d132._count(rows),
            'jobs_a_reader': {s: len(its) for s, its in jobs.items()},
            'jobs_sha256': {s: d132._sha(d132._json_bytes(its)) for s, its in jobs.items()},
            'sha256': {name: d132._sha(data) for name, data in files().items()},
            'wording_sha256': wording_hashes(), 'code_sha256': code_hashes()}


def freeze(out: Path = DEFAULT_OUT, record: Path = DEFAULT_RECORD, mv127: Path = d132.DEFAULT_OUT) -> dict:
    """Write the two private files once and the tracked record. No request, no draw, no text of the sample in the record."""
    out = Path(out)
    if (out / 'run').exists():
        raise SystemExit('refused: a run exists; the freeze comes before it')
    rows = sample_rows(mv127)
    isolation = d132.check_isolation(d132.MOVES, {r['doc'] for r in rows if r['source'] == 'private'})
    for name, data in files().items():
        d132.put(out / name, data)
    frozen, sec = _frozen(rows), d132._seconds()
    minutes = {r: round(sum(frozen['jobs_a_reader'].values()) * sec[r]['mark'] / 60) for r in d132.READERS}
    obj = {
        'status': 'frozen', 'row': 'MV-128', 'decision': 'D-135', 'gate': 'd135_own_conclusion', 'provisional': True,
        'not_a_gate_pass': True, 'basis': 'LLM-built wording, check sentences and bar; no expert or operator judgment.',
        'requests_sent': 0, 'gpu_used': False, 'cloud_spend_usd': 0.0, 'step2_run': False,
        'step2_precondition': 'An independent D-034 audit of this freeze is recorded as passed, the pull request is merged, '
                              'and round 1 of MV-127 can send no more requests (the command ready says so).',
        'outcomes': ['shown_to_the_operator_as_a_candidate', 'scheme_frozen_without_it'],
        'attempts': 'One wording, one reading, one evaluation. No repair reading and no second wording.',
        'counted_on': {
            'answered': 'All sentences of the sample: the share that both readers answered with yes or no for all three '
                        'marks. Unsure is no answer.',
            'repeat': 'For each reader and mark: the sentences of the tenth of the chunks read twice that have yes or no both '
                      'times.',
            'repeat_answered': 'For each reader and mark: all sentences of that tenth, the share that has yes or no both '
                               'times (D-143).',
            'kappa, low, agreed_yes': 'The sentences answered as above, private and public together.',
            'share': 'The sentences answered as above on which both readers gave the candidate yes: the share on which both '
                     'also gave the present mark yes.',
            'kappa between marks': 'The sentences answered as above on which the two readers agree on the candidate and also '
                                   'agree on the present mark, yes or no: the agreed answer to one against the other. This '
                                   'one decides. Beside it, deciding nothing: the same with a disagreement counted as no.',
            'check': 'The check sentences, each reader apart; no answer is wrong.'},
        'reported_beside': 'Private and public apart; the roles both readers gave in round 1 of MV-127, for each of its three '
                           'wordings, only if that round has a valid score. They decide nothing.',
        'readers': d132.READERS,
        'decoding': dict(temperature=0, max_tokens=d132.MAX_TOKENS, attempts=d132.ATTEMPTS, chunk=d132.CHUNK),
        'sample': dict(file=f'output/moves/mv127-r313/{SAMPLE}', sha256=SAMPLE_SHA256, draw='none; MV-127 drew it'),
        'isolation': isolation, 'mv78_seconds_a_mark_job': {r: sec[r]['mark'] for r in d132.READERS},
        'estimated_minutes': minutes, 'step2_commands': step2_commands(minutes), **frozen}
    data = d132._json_bytes(obj)
    Path(record).parent.mkdir(parents=True, exist_ok=True)
    Path(record).write_bytes(data)
    return dict(record_sha256=d132._sha(data), **{k: obj[k] for k in ('sha256', 'population', 'jobs_a_reader',
                                                                     'estimated_minutes', 'isolation')})


def verify_freeze(out: Path = DEFAULT_OUT, record: Path = DEFAULT_RECORD, mv127: Path = d132.DEFAULT_OUT) -> dict:
    """Compute the sample's hash, the jobs, the wording, the bar and the isolation again; refuse on any difference."""
    held, rows = d132._load(record), sample_rows(mv127)
    now = json.loads(json.dumps(_frozen(rows)))
    changed = [k for k in now if now[k] != held.get(k)] + ['sample'] * (held['sample']['sha256'] != SAMPLE_SHA256)
    if changed:
        raise SystemExit(f'refused: {changed} differ from the record')
    for name, want in held['sha256'].items():
        if not (Path(out) / name).is_file() or d132._sha((Path(out) / name).read_bytes()) != want:
            raise SystemExit(f'refused: {name} is missing or differs from the record')
    return dict(ok=True, record_sha256=d132._sha(Path(record).read_bytes()), sample_sha256=SAMPLE_SHA256,
                isolation=d132.check_isolation(d132.MOVES, {r['doc'] for r in rows if r['source'] == 'private'}))


# --- the commands -------------------------------------------------------------------------------------------------

def step2_commands(minutes: dict | None = None) -> dict[str, str]:
    """Every command of Step 2 in its order. ``merged`` and ``ready`` are the two conditions. The readers claim a model
    on a named card, because ``check_model`` refuses the plain name that a plain claim puts in $GQ_MODEL (D-142)."""
    minutes = minutes or dict.fromkeys(d132.READERS, 40)
    gq, run = '/work/gpuqueue/bin/gq run', '/work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion'
    pinned = 'experiments/d135_own_conclusion.py experiments/preregistration/d135_own_conclusion.json'

    def env(n):
        return f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'
    out = {'merged': f'git fetch -q origin main && git diff --exit-code --stat origin/main -- {pinned} && echo merged',
           'ready': f'{run} ready',
           'verify': f'{gq} -c cpu:1 -e 2m -n "embed-write MV-128 verify" -- env {env(1)} {run} verify-freeze'}
    for r, model in d132.READERS.items():  # MV-78's seconds a job, 30 % more, and ten minutes for the load
        out[f'read_{r}'] = (f'{gq} -c llm={CARD[r]}.{model} -e {int(minutes[r] * 1.3) + 10}m -n "embed-write MV-128 read '
                            f'{r}" -- bash -c \'{env(1)} {run} read --reader {r} --model "$GQ_MODEL"\'')
    out['score'] = f'{gq} -c cpu:2 -e 5m -n "embed-write MV-128 score" -- env {env(2)} {run} score'
    theirs = d132.step2_commands()  # the unload that checks for other leases (D-089), for our own journals
    return out | {f'unload_{r}': theirs[f'unload_{r}'].replace('d132_definition_round', 'd135_own_conclusion').replace(
        'MV-127', 'MV-128') for r in d132.READERS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'ready', 'read', 'score', 'used-model'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=DEFAULT_OUT)
        p.add_argument('--record', type=Path, default=DEFAULT_RECORD)
        p.add_argument('--mv127', type=Path, default=d132.DEFAULT_OUT)
        if name in ('read', 'used-model'):
            p.add_argument('--reader', choices=list(d132.READERS), required=True)
        if name == 'read':
            p.add_argument('--model', required=True)
    a = ap.parse_args(argv)
    if a.command == 'freeze':
        got = freeze(a.out, a.record, a.mv127)
    elif a.command == 'used-model':
        heads = [h for s in STAGES for h in d132.load_journal(d132._journal_path(a.out, s, a.reader))[1]]
        print(max(heads, key=lambda h: h['started_at'])['model'])
        return 0
    elif a.command == 'ready':
        got = dict(ready=round_1_ended(a.mv127))
    else:
        got = verify_freeze(a.out, a.record, a.mv127)
        if a.command == 'read':
            if not round_1_ended(a.mv127):
                raise SystemExit('refused: round 1 of MV-127 may still send requests; it goes first (D-135 item 3)')
            got = read(a.out, a.mv127 / SAMPLE, a.reader, a.model)
        elif a.command == 'score':
            res = score(a.out, a.mv127)
            got = dict(file='results.json', sha256=d132.put(a.out / 'results.json', d132._json_bytes(res)),
                       valid=res['valid'], repeated=res['repeated'], decision=res['decision'])
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0 if got != dict(ready=False) else 1


if __name__ == '__main__':
    sys.exit(main())
