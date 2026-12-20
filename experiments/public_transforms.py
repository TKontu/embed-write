"""BM-08: does whitening help, and do fewer dimensions suffice, when BGE-M3 carries sentence roles that people labelled
(row BM-08 of docs/todo-08-evaluation.md, frozen by D-158; D-034, D-157)?

The row is the specification. Input: BM-07's stored arm S, pinned by sha256; nothing is encoded. Baseline C is that arm
as it stands. Five transforms, each fitted on the centred ``train`` vectors alone: ZCA whitening (W), the mean and the
first two principal directions removed (T), the first 512, 256 and 128 principal components (D512, D256, D128). Tasks
and figures are BM-07's. A component check: no gate, no flag, no default, nothing about our own reports.

Callers, its own command line (unwired by design: a component check, D-158). CPU only, no network, no encoder::

    python -m experiments.public_transforms count | freeze | verify-freeze | evaluate

Reused by import, not copied: BM-07's loader of its vectors and its task 1 fit (``public_context``); BM-06's pool,
vectors of length 1, macro-F1, neighbours, P@5, readings' form, run files and guards (``public_encoders``); BM-04's
position and length columns, centring and draws (``public_roles``); BM-05's fit. W and T follow
``arms.whitening.fit_whitening`` and ``fit_abtt``, whose pure-Python eigendecomposition is too slow at 1,024
dimensions; tests hold the two equal.

What the row leaves open is fixed in ``CHOICES`` and is part of the freeze.

Memory: BM-07's loader reads its four arms (about 240 MB), of which one is kept; then C and one transform of it at a
time (14,708 x 1,024 in float64: 120 MB each) with the copies of two fits; neighbours in blocks of 256 read sentences.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
import contextlib
import json
import os
from pathlib import Path

import numpy as np

from experiments import moves_inventory as mi
from experiments import public_context as pc
from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_roles_fit as fit
from experiments.arms import contextual_prefix, whitening
from service import network_guard

ROW, GATE, DECISION = 'BM-08', 'public_transforms', 'D-158'
VERSION = 'public-transforms-v1'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
Paths = namedtuple('Paths', 'data out vectors record')  # ``vectors``: BM-07's folder
PRODUCTION = Paths(data=pr.OUT, out=pr.OUT / 'bm08', vectors=pc.PRODUCTION.out,
                   record=HERE / 'preregistration' / f'{GATE}.json')
SOURCE, DIMS = 'S', 1024
THREADS = 4  # as BM-07's evaluate
ENVIRONMENT = {'numpy': pe.VERSIONS['cpu']['numpy'], 'threads': [str(THREADS)] * 3}

# --- the rules ----------------------------------------------------------------------------------------------------

SEED = 91000107
BASE, EPS, DIRECTIONS = 'C', 1e-6, 2
KEPT = {'D512': 512, 'D256': 256, 'D128': 128}
LARGEST_LOSS = 0.03
SAME, TIED = 1e-9, 1e-12
READINGS = ('better than the plain vector', 'no better than the plain vector', 'not decided')
KEPT_READINGS = ('keeps the role', 'loses the role', 'not decided')
AS_BM06 = {**dict(zip(READINGS, pe.READINGS)), pe.NOT_CONVERGED: pe.NOT_CONVERGED}
CONSEQUENCES = (
    'better on both tasks: the transform is measured first on our own roles once the scheme is frozen, and is named to '
    'the operator with G-03',
    'no better on both: it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason',
    'it stays undecided; no other eps or number of directions without a new row')
SMALLEST = ('the smallest D that keeps the role on both tasks is named with G-03.5 as a candidate for a smaller index; '
            'anything else stays undecided, and there are no other dimensions without a new row')
RULES = {
    'W and T': {READINGS[0]: 'difference >= 0.03 and the lower end of its interval > 0',
                READINGS[1]: 'difference < 0.01', READINGS[2]: 'otherwise'},
    'D512, D256 and D128': {KEPT_READINGS[0]: 'the lower end of the interval > -0.03',
                            KEPT_READINGS[1]: 'difference <= -0.03 and the upper end of its interval < 0',
                            KEPT_READINGS[2]: 'otherwise'},
    pe.NOT_CONVERGED: 'task 1 only, read first: the fit of the arm or of C',
    'difference': 'arm minus C, unrounded; a difference or interval end that is no finite number refuses',
    'consequence': list(CONSEQUENCES), 'smallest': SMALLEST}
ARM_RULES = {
    'C': "BM-07's arm S as it stands: scaled to length 1, the mean of its own abstract removed",
    'W': 'ZCA whitening: (x - m) E diag(1 / sqrt(max(v, 0) + 1e-6)) E^T, with m the mean, v the variances and E the '
         'principal directions of the centred train vectors, covariance with n - 1',
    'T': 'all-but-the-top: (x - m) without its parts along the first 2 principal directions',
    'D512': 'the first 512 principal components of x - m', 'D256': 'the first 256', 'D128': 'the first 128'}
CHOICES = {
    'seed': f'default_rng({SEED}).integers(0, n, (2000, n)) over the n read abstracts, dev then test in file order; '
            'one set of draws for every arm, both tasks and the figures beside; quantiles 0.025 and 0.975',
    'fit_of_the_transforms': 'one mean and one covariance of all 11,333 centred train vectors, also those that are '
                             'zero and the 234 that leave the pool; the same for every arm',
    'order_of_directions': 'variance, largest first; a variance under 0 by rounding counts as 0',
    'sign_of_a_direction': 'its entry of largest size is positive, the first such entry on a tie; no figure '
                           'depends on it',
    'equal_variances': f'if the variances on both sides of a cut (2, 128, 256, 512) differ by no more than {TIED} '
                       'times the largest, the arm is not defined and evaluate refuses; equal variances elsewhere '
                       'change no figure',
    'task1': "the transformed vectors as they are, not scaled to length 1, as BM-07 takes its centred vectors; after "
             "BM-04's 45 columns, each column standardised on the train rows, then BM-05's minimise",
    'task2': 'the transformed vectors scaled to length 1',
    'zero_vectors': f'a centred vector shorter than {pe.ZERO} is rounding noise (an abstract of one sentence gives 0): '
                    'it counts as zero in every arm, so that no transform can enlarge the noise, and so does a vector '
                    'shorter than that after the transform; its cosines are 0, and it is counted. Task 1 takes it as '
                    'the transform gives it',
    'order_of_the_readings': 'tried in the order of the row; for a D, should the difference lie outside its own '
                             "interval so that both hold, 'keeps the role' comes first",
    'smallest': 'the smallest D that reads keeps the role on both tasks, whatever the larger ones read',
    'share_of_the_variance': 'sum of the first variances over the sum of all, of the centred train vectors',
    'same_as_bm07': f"every figure of C differs from BM-07's S by at most {SAME}, and the same fits converged; "
                    'otherwise evaluate refuses before a transform is fitted. How a fit ended (iterations, objective, '
                    'gradient) is noted, not compared',
    'number_format': 'vectors stored in float32, all arithmetic in float64, numpy.linalg.eigh of the covariance',
    'threads': f"{THREADS}, as BM-07's evaluate: another number of threads changes the last digits of sums, variances "
               'and directions; evaluate refuses another number or another numpy',
    'as_bm07': {k: pc.CHOICES[k] for k in ('same_fifth', 'as_bm06')}}

_refuse = pe._refuse


def reading(difference, interval, converged=True) -> str:
    """W and T: BM-06's bars and order, in the words of this row."""
    got = pe.reading(difference, interval[0], converged)
    return next(mine for mine, theirs in AS_BM06.items() if theirs == got)


def kept_reading(difference, interval, converged=True) -> str:
    """D512, D256 and D128: is the loss small enough?"""
    if not all(map(pe._finite, (difference, *interval))):
        raise _refuse(f'a difference or interval end is not a finite number: {difference!r}, {interval!r}')
    if not converged:
        return pe.NOT_CONVERGED
    if interval[0] > -LARGEST_LOSS:
        return KEPT_READINGS[0]
    return KEPT_READINGS[1] if difference <= -LARGEST_LOSS and interval[1] < 0 else KEPT_READINGS[2]


def consequence(task1, task2) -> str:
    if task1 not in AS_BM06 or task2 not in READINGS:
        raise _refuse('not a reading of this row')
    return CONSEQUENCES[pe.CONSEQUENCES.index(pe.consequence(AS_BM06[task1], AS_BM06[task2]))]


def smallest_kept(readings):
    """The arm with the fewest dimensions whose two readings are 'keeps the role', or None."""
    for task1, task2 in readings.values():
        if task1 not in (*KEPT_READINGS, pe.NOT_CONVERGED) or task2 not in KEPT_READINGS:
            raise _refuse('not a reading of this row')
    return min((a for a, both in readings.items() if set(both) == {KEPT_READINGS[0]}), key=KEPT.get, default=None)


def draw_weights(n) -> np.ndarray:
    """How often each abstract is drawn, one row for each draw (BM-04's draws, this row's seed)."""
    return np.stack(pr._boot_weights(range(n), n, SEED, pe.DRAWS))


# --- the transforms (pure) ----------------------------------------------------------------------------------------

def principal(X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, variances (largest first) and principal directions (rows) of X, covariance with n - 1."""
    mean = X.mean(0)
    Z = X - mean
    values, E = np.linalg.eigh(Z.T @ Z / (len(X) - 1))
    values, E = np.maximum(values[::-1], 0.0), E.T[::-1]
    largest = E[np.arange(len(E)), np.abs(E).argmax(1)]
    return mean, values, E * np.sign(largest)[:, None]


def matrices(values, E) -> dict:
    """The matrix M of each arm: a vector x becomes (x - mean) @ M."""
    for k in (DIRECTIONS, *KEPT.values()):
        if not values[k - 1] - values[k] > TIED * values[0]:
            raise _refuse(f'directions {k} and {k + 1} have equal variance: the arm is not defined')
    return {'W': E.T / np.sqrt(values + EPS) @ E,
            'T': np.eye(len(E)) - E[:DIRECTIONS].T @ E[:DIRECTIONS],
            **{arm: E[:k].T for arm, k in KEPT.items()}}


def variance_shares(values) -> dict:
    return {arm: float(values[:k].sum() / values.sum()) for arm, k in {'T': DIRECTIONS, **KEPT}.items()}


def directions(V, blank) -> tuple[np.ndarray, int]:
    """Vectors of length 1, zero where ``blank`` or too short, and how many are zero."""
    U = np.where(blank[:, None], 0.0, pe.unit(V)[0])
    return U, int((~U.any(1)).sum())


def same_figures(mine, theirs, where='S') -> None:
    """Refuses unless every figure of C is BM-07's; of a fit only whether it converged."""
    if isinstance(mine, dict) and isinstance(theirs, dict) and mine.keys() == theirs.keys():
        for k in mine.keys() & {'converged'} or mine:
            same_figures(mine[k], theirs[k], f'{where}/{k}')
    elif mine != theirs and not (pe._finite(mine) and pe._finite(theirs) and abs(mine - theirs) <= SAME):
        raise _refuse(f'C does not give the figures of BM-07 at {where}')


# --- the input ----------------------------------------------------------------------------------------------------

def vector_hashes(at) -> dict:
    """BM-07's freeze, results and finished run, and every block of its arm S."""
    folder = Path(at.vectors)
    done = pe._load_json(folder / 'encode' / 'done.json')
    blocks = sorted(f for f, b in done['blocks'].items() if b['arm'] == SOURCE)
    files = ['freeze.json', 'results.json', 'encode/done.json', *(f'encode/{f}' for f in blocks)]
    missing = [f for f in files if not (folder / f).is_file()]
    if missing:
        raise _refuse(f'{folder} lacks {missing}')
    return {f: pr.sha256(folder / f) for f in files}


def load_vectors(at, rows) -> tuple[dict, str]:
    """BM-07's arm S for each split in file order, by BM-07's own loader and guards, and the run it comes from."""
    V, done = pc.load_vectors(pc.PRODUCTION._replace(data=at.data, out=at.vectors),
                              pr.sha256(Path(at.vectors) / 'freeze.json'), rows)
    if any(v.shape[1] != DIMS for v in V[SOURCE].values()):
        raise _refuse(f'the vectors do not have {DIMS} dimensions')
    return V[SOURCE], done['run_id']


def count(at=PRODUCTION) -> dict:
    """BM-06's hashes and counts, and the shape of the stored vectors. Counts only; no text is shown."""
    return {**pe.count(at), 'vectors': {s: list(v.shape) for s, v in load_vectors(at, pe.load_rows(at))[0].items()}}


def bm07_figures(at) -> dict:
    theirs = pe._load_json(Path(at.vectors) / 'results.json')
    if theirs.get('row') != pc.ROW or theirs.get('freeze_sha256') != pr.sha256(Path(at.vectors) / 'freeze.json'):
        raise _refuse('results.json is not the result of the BM-07 run that made the vectors')
    return theirs['arms'][SOURCE]


# --- freeze -------------------------------------------------------------------------------------------------------

def environment() -> dict:
    """numpy, and the thread caps of the three libraries it can stand on."""
    return {'numpy': np.__version__, 'threads': [os.environ.get(f'{lib}_NUM_THREADS') for lib in ('OPENBLAS', 'OMP',
                                                                                                  'MKL')]}


def code_hashes() -> dict:
    """Every file of this repository whose functions run in ``evaluate`` (a test traces it), and the definition of W and
    T. Files that are only imported are not in the list."""
    files = [Path(__file__), *(Path(m.__file__) for m in (mi, pc, pe, pr, fit, contextual_prefix, whitening,
                                                           network_guard))]
    return {str(f.resolve().relative_to(REPO)): pr.sha256(f) for f in sorted(files)}


def step2_commands(at) -> dict:
    record = Path(at.record)
    with contextlib.suppress(ValueError):
        record = record.resolve().relative_to(REPO)
    where = ' '.join(f'--{k} {v}' for k, v in {**at._asdict(), 'record': record}.items())

    def cmd(n, minutes, what):
        return (f'/work/gpuqueue/bin/gq run -c cpu:{n} -e {minutes}m -n "embed-write BM-08 step 2 {what} (thread cap '
                f'{n})" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} '
                f'MKL_NUM_THREADS={n} {pe.CPU_PYTHON} -m experiments.{GATE} {what} {where}')
    return {'verify_freeze': cmd(2, 2, 'verify-freeze'), 'evaluate': cmd(THREADS, 10, 'evaluate')}


def _pinned(at) -> dict:
    hashes, counted = vector_hashes(at), count(at)
    return json.loads(json.dumps({
        'row': ROW, 'gate': GATE, 'decision': DECISION, 'version': VERSION,
        'component_check': 'no gate, no flag, no default, nothing about our own reports',
        'transforms_fitted_on_the_dataset': 0, 'gpu_runs': 0,
        'data': {'licence': 'Apache-2.0 (repository licence)', 'sha256': counted['sha256'],
                 'counts': counted['counts'], 'inputs': counted['inputs']},
        'vectors': {'row': pc.ROW, 'arm': SOURCE, 'shape': counted['vectors'], 'sha256': hashes},
        'arms': ARM_RULES, 'base': BASE, 'eps': EPS, 'directions': DIRECTIONS, 'kept': KEPT, 'tied': TIED,
        'bars': {**pe.BARS, 'largest_loss': LARGEST_LOSS}, 'rules': RULES, 'choices': CHOICES,
        'seed': SEED, 'draws': pe.DRAWS, 'k': pe.K, 'tolerance': SAME,
        'fit': {'l2': pe.L2, 'gradient': fit.TOL, 'max_iterations': fit.MAX_ITER}, 'environment': ENVIRONMENT,
        'step2_commands': step2_commands(at), 'code_sha256': code_hashes()}))


RESULTS = 'results.json'


def freeze(at=PRODUCTION) -> dict:
    """Write ``freeze.json`` and the run record. Hashes, shapes, counts and rules; no transform is fitted."""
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
    """Figures, intervals and readings of both tasks, once."""
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not merged(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    target = Path(at.out) / RESULTS
    if target.exists():
        raise _refuse('already evaluated')
    if environment() != ENVIRONMENT:
        raise _refuse(f'evaluate needs {ENVIRONMENT}, got {environment()}')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        return _evaluate(at, digest, target)


def _evaluate(at, digest, target) -> dict:
    rows = pe.load_rows(at)
    train, read = pr.rows_of(rows['train']), pe.read_rows(rows)
    pool_at = pe.pool_rows([r['text'] for r in train], [r['text'] for r in read])
    y, abstract = [r['label'] for r in read], np.array([r['abs'] for r in read])
    train_roles, read_roles = (np.array([pr.LABELS.index(r['label']) for r in some]) for some in (train, read))
    place_train, place_read = pr.arm_a(train, read)
    train_fifth, read_fifth = (A[:, 20:25].argmax(1) for A in (place_train, place_read))
    n = len(rows['dev']) + len(rows['test'])
    W, sizes = draw_weights(n), np.bincount(abstract, minlength=n)
    parts = {'all': np.arange(n), 'dev': np.arange(len(rows['dev'])), 'test': np.arange(len(rows['dev']), n)}
    V, run = load_vectors(at, rows)
    X = pr.centre(pe.unit(V['train'])[0], [r['abs'] for r in train])
    Z = pr.centre(pe.unit(np.concatenate([V['dev'], V['test']]))[0], [r['abs'] for r in read])
    blank_train, blank_read = (~pe.unit(A)[0].any(1) for A in (X, Z))

    def role_figures(roles, part='all') -> dict:
        mine = np.flatnonzero(np.isin(abstract, parts[part]))
        some, true = [roles[i] for i in mine], [y[i] for i in mine]
        return {'macro_f1': float(pe.macro_f1(pe.confusion(some, true, abstract[mine], n).sum(0))),
                'kappa': mi.kappa(some, true)}

    roles, info = pc._fit(place_train, place_read, train_roles)
    position = {'fit': info, **role_figures(roles)}
    arms, draws, predictions = {}, {}, {'position_and_length_alone': roles}

    def measure(arm, A, B) -> None:
        """Both tasks and the figures beside, for the train vectors A and the read vectors B of one arm."""
        roles, info = pc._fit(np.hstack([place_train, A]), np.hstack([place_read, B]), train_roles)
        alone, alone_info = pc._fit(A, B, train_roles)
        (P, short_pool), (Q, short_read) = directions(A[pool_at], blank_train[pool_at]), directions(B, blank_read)
        near = pool_at[pe.neighbours(Q, P)]
        hit = pe.hits(near, train_roles, read_roles)
        C, by_abstract = pe.confusion(roles, y, abstract, n), np.bincount(abstract, hit, minlength=n)
        share = {p: float(pe._share(by_abstract[a].sum(), sizes[a].sum())) for p, a in parts.items()}
        f1, recall = pe.role_f1(C.sum(0)), pr.recall(roles, y)
        arms[arm] = {
            'fit': info, 'zero_vectors': {'pool': short_pool, 'read': short_read},
            'task1': role_figures(roles), 'task2': {'p_at_5': share['all']},
            'beside': {
                'vectors_alone': {'fit': alone_info, **role_figures(alone)},
                'same_fifth': float(pe.hits(near, train_fifth, read_fifth).mean() / pe.K),
                'dev_test_apart': {p: {**role_figures(roles, p), 'p_at_5': share[p]} for p in ('dev', 'test')},
                'roles': {lab: {'read_sentences': int((read_roles == i).sum()), 'f1': float(f1[i]),
                                'recall': recall[lab],
                                'p_at_5': float(hit[read_roles == i].mean() / pe.K) if (read_roles == i).any()
                                else None} for i, lab in enumerate(pr.LABELS)}}}
        draws[arm] = {p: {'macro_f1': pe.macro_f1(np.tensordot(W[:, a], C[a], 1)),
                          'p_at_5': pe._share(W[:, a] @ by_abstract[a], W[:, a] @ sizes[a])} for p, a in parts.items()}
        predictions[arm] = {'roles': roles, 'vectors_alone': alone, 'neighbours': near.tolist()}

    measure(BASE, X, Z)
    same_figures(arms[BASE], bm07_figures(at))
    mean, values, E = principal(X)
    for arm, M in matrices(values, E).items():
        measure(arm, (X - mean) @ M, (Z - mean) @ M)

    def minus(a) -> dict:
        def one(part, key, have, base):
            d = draws[a][part][key] - draws[BASE][part][key]
            kept = d[np.isfinite(d)]  # a draw without any abstract of the part has no P@5; left out and counted
            return {'difference': have[key] - base[key], 'interval': pr._q(kept.tolist()),
                    'left_out': len(d) - len(kept)}
        apart = [arms[x]['beside']['dev_test_apart'] for x in (a, BASE)]
        return {'task1': one('all', 'macro_f1', arms[a]['task1'], arms[BASE]['task1']),
                'task2': one('all', 'p_at_5', arms[a]['task2'], arms[BASE]['task2']),
                'dev_test_apart': {p: {k: one(p, k, *(x[p] for x in apart)) for k in ('macro_f1', 'p_at_5')}
                                   for p in ('dev', 'test')}}
    readings, kept = {}, {}
    for a in list(arms)[1:]:
        got, read_as = minus(a), kept_reading if a in KEPT else reading
        converged = arms[a]['fit']['converged'] and arms[BASE]['fit']['converged']
        got['task1']['reading'] = read_as(got['task1']['difference'], got['task1']['interval'], converged)
        got['task2']['reading'] = read_as(got['task2']['difference'], got['task2']['interval'])
        both = got['task1']['reading'], got['task2']['reading']
        if a in KEPT:
            kept[a] = both
        else:
            got['consequence'] = consequence(*both)
        readings[f'{a} minus {BASE}'] = got
    result = {'row': ROW, 'freeze_sha256': digest,
              'basis': 'CSAbstruct dev and test, crowd labels of the dataset; no expert of this project judged any',
              'read_sentences': len(read), 'read_abstracts': n, 'pool': len(pool_at),
              'left_out_of_the_pool': len(train) - len(pool_at), 'draws': pe.DRAWS, 'seed': SEED,
              'environment': environment(), 'vectors_of_run': run,
              'same_as_bm07': {'results_sha256': pr.sha256(Path(at.vectors) / 'results.json'), 'tolerance': SAME},
              'readings': readings, 'smallest_that_keeps_the_role': smallest_kept(kept), 'smallest_means': SMALLEST,
              'share_of_the_variance': variance_shares(values), 'position_and_length_alone': position, 'arms': arms}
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
