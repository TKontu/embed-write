"""BM-09: does late chunking still find better examples when the place in the abstract is held equal (row BM-09 of
docs/todo-08-evaluation.md, frozen by D-160; D-034, D-157)?

The row is the specification. Input: BM-07's stored arms S (the sentence alone), L (late chunking) and M (the sentence
alone, pooled as L), pinned by sha256; nothing is encoded or fitted. The control: the neighbours of a sentence come only
from the pool sentences in the same fifth of their abstract. Written S', L', M'; the reading is taken from L' minus S'.
A component check: no gate, no flag, no default, nothing about our own reports.

Callers, its own command line (unwired by design: a component check, D-160). CPU only, no network, no encoder::

    python -m experiments.public_place count | freeze | verify-freeze | evaluate

Reused by import, not copied: BM-07's loader of its vectors (``public_context``); BM-06's pool, vectors of length 1,
neighbours and ties, P@5, readings' form, run files and guards (``public_encoders``); BM-04's centring and draws
(``public_roles``); BM-08's paths, environment and comparison with BM-07 (``public_transforms``).

What the row leaves open is fixed in ``CHOICES`` and is part of the freeze.

Memory: BM-07's loader reads its four arms (about 240 MB); the centred vectors of three arms in float64 (3 x 14,474 x
1,024: about 360 MB); neighbours in blocks of 256 read sentences.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np

from experiments import public_context as pc
from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_transforms as pt
from experiments.arms import contextual_prefix
from service import network_guard

ROW, GATE, DECISION = 'BM-09', 'public_place', 'D-160'
VERSION = 'public-place-v1'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
Paths = pt.Paths  # ``vectors``: BM-07's folder
PRODUCTION = Paths(data=pr.OUT, out=pr.OUT / 'bm09', vectors=pc.PRODUCTION.out,
                   record=HERE / 'preregistration' / f'{GATE}.json')

# --- the rules ----------------------------------------------------------------------------------------------------

SEED = 91000108
SOURCES = ('S', 'L', 'M')
POOLS = {'whole': 1, 'fifth': 5, 'tenth': 10}  # into how many parts an abstract is cut
ARMS = {**{a: (a, 'whole') for a in SOURCES}, **{f"{a}'": (a, 'fifth') for a in SOURCES},
        'S tenth': ('S', 'tenth'), 'L tenth': ('L', 'tenth')}
READ = ("L'", "S'")
BESIDE = (("S'", 'S'), ("L'", 'L'), ("S'", 'L'), ("L'", "M'"), ("M'", "S'"), ('L tenth', 'S tenth'))
SAME = pt.SAME
READINGS = ('better also at the same place', 'no better at the same place', 'not decided')
CONSEQUENCES = {
    READINGS[0]: 'late chunking is measured first, for examples only, on our own roles once the scheme is frozen, and '
                 'is named to the operator with G-03',
    READINGS[1]: 'late chunking leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason',
    READINGS[2]: 'it stays undecided; no other control, length or pooling without a new row'}
RULES = {
    READINGS[0]: 'difference >= 0.03 and the lower end of its interval > 0', READINGS[1]: 'difference < 0.01',
    READINGS[2]: 'otherwise',
    'difference': "P@5 of L' minus P@5 of S', unrounded; a difference or interval end that is no finite number refuses",
    'control': 'the neighbours of a read sentence come only from the pool sentences in the same fifth of their '
               "abstract; the same pool for S', L' and M'",
    'consequence': CONSEQUENCES}
CHOICES = {
    'seed': f'default_rng({SEED}).integers(0, n, (2000, n)) over the n read abstracts, dev then test in file order; '
            'one set of draws for every arm and contrast; quantiles 0.025 and 0.975',
    'fifth': 'sentence i of n, counted from 0: min(4, floor(5 i / n)), as BM-07',
    'tenth': 'the same rule with ten parts: min(9, floor(10 i / n)); S and L only',
    'relative_place': 'i / n, the number that the fifth cuts, so 0 for the first sentence and under 1 for the last; '
                      'the distance is the mean of its absolute difference over all five neighbours of all read '
                      'sentences',
    'one_sentence': 'an abstract of one sentence stands in the first fifth and the first tenth, at relative place 0, '
                    'and its centred vector is zero',
    'zero_vectors': f'a centred vector shorter than {pe.ZERO} is zero, as BM-07: its cosines are 0, so its neighbours '
                    'are the first five sentences of its part of the pool in file order; counted for each arm',
    'short_part': f'a part of the pool with fewer than {pe.K} sentences: for the fifths freeze refuses; for the tenths '
                  'no figure with that pool is given (null), and nothing else changes',
    'random_draw': 'the exact expectation for five sentences drawn without return from the same part of the pool: the '
                   "share of that part that has the read sentence's role, averaged over the read sentences; no "
                   'simulation, no interval; given for each of the three pools',
    'same_as_bm07': f'P@5 of S, L and M with the whole pool, also for each role and for dev and test apart, their '
                    f"share in the same fifth and their zero vectors differ from BM-07's by at most {SAME}; otherwise "
                    'evaluate refuses before any neighbour under the control is computed',
    'p_stays_out': "BM-07's arm P is read by its loader, which checks all four arms, and is then left aside",
    'number_format': 'vectors stored in float32, all arithmetic in float64',
    'threads': f"{pt.THREADS}, as BM-07's evaluate; evaluate refuses another number or another numpy",
    'as_bm06': {k: pe.CHOICES[k] for k in ('same_text', 'ties', 'share')}}

_refuse = pe._refuse


def reading(difference, low) -> str:
    """BM-06's bars and order, in the words of this row."""
    return READINGS[pe.READINGS.index(pe.reading(difference, low))]


def draw_weights(n) -> np.ndarray:
    """How often each abstract is drawn, one row for each draw (BM-04's draws, this row's seed)."""
    return np.stack(pr._boot_weights(range(n), n, SEED, pe.DRAWS))


# --- the place and the control (pure) -----------------------------------------------------------------------------

def part_of(rows, k) -> np.ndarray:
    """Which of the k parts of its abstract each sentence stands in."""
    return np.array([min(k - 1, k * r['i'] // r['n']) for r in rows], int)


def place_of(rows) -> np.ndarray:
    return np.array([r['i'] / r['n'] for r in rows])


def mean_distance(near, pool_place, read_place) -> float:
    return float(np.abs(pool_place[near] - read_place[:, None]).mean())


def held_neighbours(Q, P, read_part, pool_part) -> np.ndarray:
    """BM-06's neighbours of each row of Q among the rows of P in the same part; row numbers of P."""
    near = np.empty((len(Q), pe.K), int)
    for part in np.unique(read_part):
        mine, inside = np.flatnonzero(read_part == part), np.flatnonzero(pool_part == part)
        if len(inside) < pe.K:
            raise _refuse(f'part {part} of the pool has fewer than {pe.K} sentences')
        near[mine] = inside[pe.neighbours(Q[mine], P[inside])]
    return near


def role_counts(pool_part, pool_roles, k) -> np.ndarray:
    """Pool sentences by part and role."""
    counts = np.zeros((k, len(pr.LABELS)), int)
    np.add.at(counts, (pool_part, pool_roles), 1)
    return counts


def expected_hits(pool_part, pool_roles, read_part, read_roles) -> np.ndarray:
    """Expected hits of five pool sentences drawn at random from the read sentence's own part."""
    counts = role_counts(pool_part, pool_roles, max(pool_part.max(), read_part.max()) + 1)
    return pe.K * counts[read_part, read_roles] / counts.sum(1)[read_part]


# --- the input ----------------------------------------------------------------------------------------------------

def vector_hashes(at) -> dict:
    """BM-07's freeze, results and finished run, and every block of its arms S, L and M."""
    folder = Path(at.vectors)
    done = pe._load_json(folder / 'encode' / 'done.json')
    blocks = sorted(f for f, b in done['blocks'].items() if b['arm'] in SOURCES)
    files = ['freeze.json', 'results.json', 'encode/done.json', *(f'encode/{f}' for f in blocks)]
    missing = [f for f in files if not (folder / f).is_file()]
    if missing:
        raise _refuse(f'{folder} lacks {missing}')
    return {f: pr.sha256(folder / f) for f in files}


def load_vectors(at, rows) -> tuple[dict, str]:
    """BM-07's arms S, L and M for each split in file order, by its own loader and guards, and the run they are from."""
    V, done = pc.load_vectors(pc.PRODUCTION._replace(data=at.data, out=at.vectors),
                              pr.sha256(Path(at.vectors) / 'freeze.json'), rows)
    if any(v.shape[1] != pt.DIMS for a in SOURCES for v in V[a].values()):
        raise _refuse(f'the vectors do not have {pt.DIMS} dimensions')
    return {a: V[a] for a in SOURCES}, done['run_id']


def sentences(rows) -> tuple[list, list, np.ndarray]:
    """The train sentences, the read sentences, and which train sentences are the pool."""
    train, read = pr.rows_of(rows['train']), pe.read_rows(rows)
    return train, read, pe.pool_rows([r['text'] for r in train], [r['text'] for r in read])


def count(at=PRODUCTION) -> dict:
    """BM-06's hashes and counts, the shape of the stored vectors and the size of each part. No text is shown."""
    rows = pe.load_rows(at)
    train, read, pool_at = sentences(rows)
    parts = {}
    for name, k in POOLS.items():
        if k > 1:
            of_train = part_of(train, k)
            parts[name] = {side: np.bincount(some, minlength=k).tolist() for side, some in (
                ('train', of_train), ('pool', of_train[pool_at]), ('read', part_of(read, k)))}
    return {**pe.count(at), 'parts': parts, 'vectors': {
        a: {s: list(v.shape) for s, v in V.items()} for a, V in load_vectors(at, rows)[0].items()}}


def bm07_figures(at) -> dict:
    """What BM-07 reports for each arm and this row can repeat."""
    theirs = pe._load_json(Path(at.vectors) / 'results.json')
    if theirs.get('row') != pc.ROW or theirs.get('freeze_sha256') != pr.sha256(Path(at.vectors) / 'freeze.json'):
        raise _refuse('results.json is not the result of the BM-07 run that made the vectors')
    got = {}
    for a in SOURCES:
        arm, beside = theirs['arms'][a], theirs['arms'][a]['beside']
        got[a] = {'zero_vectors': arm['zero_vectors'], 'p_at_5': arm['task2']['p_at_5'],
                  'same_fifth': beside['same_fifth'],
                  'dev_test_apart': {p: v['p_at_5'] for p, v in beside['dev_test_apart'].items()},
                  'roles': {lab: {k: v[k] for k in ('read_sentences', 'p_at_5')}
                            for lab, v in beside['roles'].items()}}
    return got


# --- freeze -------------------------------------------------------------------------------------------------------

def code_hashes() -> dict:
    """Every file of this repository whose functions run in ``evaluate`` (a test traces it). Files that are only
    imported are not in the list."""
    files = [Path(__file__), *(Path(m.__file__) for m in (pc, pe, pr, pt, contextual_prefix, network_guard))]
    return {str(f.resolve().relative_to(REPO)): pr.sha256(f) for f in sorted(files)}


def step2_commands(at) -> dict:
    record = Path(at.record)
    with contextlib.suppress(ValueError):
        record = record.resolve().relative_to(REPO)
    where = ' '.join(f'--{k} {v}' for k, v in {**at._asdict(), 'record': record}.items())

    def cmd(n, minutes, what):
        return (f'/work/gpuqueue/bin/gq run -c cpu:{n} -e {minutes}m -n "embed-write BM-09 step 2 {what} (thread cap '
                f'{n})" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} '
                f'MKL_NUM_THREADS={n} {pe.CPU_PYTHON} -m experiments.{GATE} {what} {where}')
    return {'verify_freeze': cmd(2, 2, 'verify-freeze'), 'evaluate': cmd(pt.THREADS, 3, 'evaluate')}


def _pinned(at) -> dict:
    hashes, counted = vector_hashes(at), count(at)
    if min(counted['parts']['fifth']['pool']) < pe.K:
        raise _refuse(f"a fifth of the pool has fewer than {pe.K} sentences: {counted['parts']['fifth']['pool']}")
    return json.loads(json.dumps({
        'row': ROW, 'gate': GATE, 'decision': DECISION, 'version': VERSION,
        'component_check': 'no gate, no flag, no default, nothing about our own reports',
        'neighbours_computed_on_the_dataset': 0, 'gpu_runs': 0,
        'data': {'licence': 'Apache-2.0 (repository licence)', 'sha256': counted['sha256'],
                 'counts': counted['counts'], 'inputs': counted['inputs'], 'parts': counted['parts']},
        'vectors': {'row': pc.ROW, 'arms': {a: pc.ARM_RULES[a] for a in SOURCES}, 'shape': counted['vectors'],
                    'sha256': hashes},
        'pools': POOLS, 'arms': ARMS, 'contrasts': {'read': READ, 'beside': BESIDE},
        'bars': pe.BARS, 'rules': RULES, 'choices': CHOICES, 'seed': SEED, 'draws': pe.DRAWS, 'k': pe.K,
        'tolerance': SAME, 'environment': pt.ENVIRONMENT,
        'step2_commands': step2_commands(at), 'code_sha256': code_hashes()}))


RESULTS = 'results.json'


def freeze(at=PRODUCTION) -> dict:
    """Write ``freeze.json`` and the run record. Hashes, shapes, counts and rules; no neighbour is computed."""
    out = Path(at.out)
    out.mkdir(exist_ok=True)
    if (out / RESULTS).exists():
        raise _refuse('a step 2 output exists; the freeze stands')
    body = _pinned(at)
    pe._write_json(out / 'freeze.json', body)
    digest = pr.sha256(out / 'freeze.json')
    pe._write_json(at.record, pe._record(digest, body))
    return {'freeze_sha256': digest}


def verify_freeze(at=PRODUCTION, allow_step2=False) -> dict:
    out = Path(at.out)
    frozen, digest = pe._load_json(out / 'freeze.json'), pr.sha256(out / 'freeze.json')
    record = Path(at.record)
    if not record.is_file() or record.read_bytes() != pe._json_bytes(pe._record(digest, frozen)):
        raise _refuse('the run record does not match freeze.json')
    if frozen.get('code_sha256') != code_hashes():
        raise _refuse('a code file has changed since the freeze')
    present = {p.name for p in out.iterdir()}
    if RESULTS in present and not allow_step2:
        raise _refuse('a step 2 output exists')
    unknown = sorted(present - {RESULTS, 'freeze.json'})
    if unknown:
        raise _refuse(f'unknown files {unknown}')
    now = _pinned(at)
    if now != frozen:
        raise _refuse(f'{sorted(k for k in {*now, *frozen} if now.get(k) != frozen.get(k))} differ from the freeze')
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': pr.sha256(record),
            'files': sorted(present)}


# --- evaluate -----------------------------------------------------------------------------------------------------

def evaluate(at=PRODUCTION, merged=pe.merged_on_main) -> dict:
    """Figures, intervals and the reading, once."""
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not merged(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    target = Path(at.out) / RESULTS
    if target.exists():
        raise _refuse('already evaluated')
    if pt.environment() != pt.ENVIRONMENT:
        raise _refuse(f'evaluate needs {pt.ENVIRONMENT}, got {pt.environment()}')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        return _evaluate(at, digest, target)


def _evaluate(at, digest, target) -> dict:
    rows = pe.load_rows(at)
    train, read, pool_at = sentences(rows)
    train_roles, read_roles = (np.array([pr.LABELS.index(r['label']) for r in some]) for some in (train, read))
    pool_roles, abstract = train_roles[pool_at], np.array([r['abs'] for r in read])
    train_fifth, read_fifth = part_of(train, 5), part_of(read, 5)
    parts = {name: (part_of(train, k)[pool_at], part_of(read, k)) for name, k in POOLS.items()}
    given = {name: np.bincount(of_pool, minlength=POOLS[name]).min() >= pe.K for name, (of_pool, _) in parts.items()}
    n = len(rows['dev']) + len(rows['test'])
    W, sizes = draw_weights(n), np.bincount(abstract, minlength=n)
    splits = {'all': np.arange(n), 'dev': np.arange(len(rows['dev'])), 'test': np.arange(len(rows['dev']), n)}

    def figures(hit) -> dict:
        by_abstract = np.bincount(abstract, hit, minlength=n)
        share = {p: float(pe._share(by_abstract[a].sum(), sizes[a].sum())) for p, a in splits.items()}
        return {'p_at_5': share['all'], 'dev_test_apart': {p: share[p] for p in ('dev', 'test')},
                'roles': {lab: {'read_sentences': int((read_roles == i).sum()),
                                'p_at_5': float(hit[read_roles == i].mean() / pe.K) if (read_roles == i).any()
                                else None} for i, lab in enumerate(pr.LABELS)}}

    V, run = load_vectors(at, rows)
    vectors, zero = {}, {}
    for a in SOURCES:
        X = pr.centre(pe.unit(V[a]['train'])[0], [r['abs'] for r in train])
        Z = pr.centre(pe.unit(np.concatenate([V[a]['dev'], V[a]['test']]))[0], [r['abs'] for r in read])
        (P, short_pool), (Q, short_read) = pe.unit(X[pool_at]), pe.unit(Z)
        vectors[a], zero[a] = (Q, P), {'pool': short_pool, 'read': short_read}
    del V
    arms, draws, predictions = {}, {}, {}

    def measure(name) -> None:
        source, pool = ARMS[name]
        if not given[pool]:
            arms[name] = predictions[name] = None
            return
        of_pool, of_read = parts[pool]
        near = pool_at[held_neighbours(*vectors[source], of_read, of_pool)]
        hit = pe.hits(near, train_roles, read_roles)
        by_abstract = np.bincount(abstract, hit, minlength=n)
        arms[name] = {**figures(hit), 'mean_distance_in_place': mean_distance(near, place_of(train), place_of(read))}
        if pool == 'whole':
            arms[name]['same_fifth'] = float(pe.hits(near, train_fifth, read_fifth).mean() / pe.K)
        draws[name] = {p: pe._share(W[:, a] @ by_abstract[a], W[:, a] @ sizes[a]) for p, a in splits.items()}
        predictions[name] = near.tolist()

    theirs = bm07_figures(at)
    for a in SOURCES:
        measure(a)
        mine = {**{k: arms[a][k] for k in theirs[a] if k != 'zero_vectors'}, 'zero_vectors': zero[a]}
        try:
            pt.same_figures(mine, theirs[a], a)
        except SystemExit as exc:
            raise _refuse(f"{a} with the whole pool does not give BM-07's figures ({exc})") from None
    for name in ARMS:
        if name not in arms:
            measure(name)

    def minus(a, b):
        if arms[a] is None or arms[b] is None:
            return None

        def one(part, have, base) -> dict:
            d = draws[a][part] - draws[b][part]
            kept = d[np.isfinite(d)]  # a draw without any abstract of the part has no P@5; left out and counted
            return {'difference': have - base, 'interval': pr._q(kept.tolist()), 'left_out': len(d) - len(kept)}
        return {**one('all', arms[a]['p_at_5'], arms[b]['p_at_5']),
                'dev_test_apart': {p: one(p, *(arms[x]['dev_test_apart'][p] for x in (a, b)))
                                   for p in ('dev', 'test')}}
    contrast = minus(*READ)
    contrast['reading'] = reading(contrast['difference'], contrast['interval'][0])
    contrast['consequence'] = CONSEQUENCES[contrast['reading']]
    result = {'row': ROW, 'freeze_sha256': digest,
              'basis': 'CSAbstruct dev and test, crowd labels of the dataset; no expert of this project judged any',
              'read_sentences': len(read), 'read_abstracts': n, 'pool': len(pool_at),
              'left_out_of_the_pool': len(train) - len(pool_at), 'draws': pe.DRAWS, 'seed': SEED,
              'environment': pt.environment(), 'vectors_of_run': run,
              'same_as_bm07': {'results_sha256': pr.sha256(Path(at.vectors) / 'results.json'), 'tolerance': SAME},
              'readings': {' minus '.join(READ): contrast},
              'beside': {' minus '.join(c): minus(*c) for c in BESIDE},
              'random_draw': {name: figures(expected_hits(of_pool, pool_roles, of_read, read_roles))
                              if given[name] else None for name, (of_pool, of_read) in parts.items()},
              'roles_in_the_pool': {name: [dict(zip(pr.LABELS, row)) for row in
                                           role_counts(of_pool, pool_roles, POOLS[name]).tolist()]
                                    for name, (of_pool, _) in parts.items()},
              'zero_vectors': zero, 'arms': arms}
    pe._write_json(target, {**result, 'predictions': predictions})
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    commands = {'count': count, 'freeze': freeze, 'verify-freeze': verify_freeze, 'evaluate': evaluate}
    for cmd in commands:
        p = sub.add_parser(cmd)
        for field in Paths._fields:
            p.add_argument(f'--{field}', type=Path, default=getattr(PRODUCTION, field))
        if cmd == 'verify-freeze':
            p.add_argument('--allow-step2-outputs', action='store_true')
    a = ap.parse_args(argv)
    at = Paths(*(getattr(a, f) for f in Paths._fields))
    extra = {'allow_step2': a.allow_step2_outputs} if a.cmd == 'verify-freeze' else {}
    print(json.dumps(commands[a.cmd](at, **extra), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
