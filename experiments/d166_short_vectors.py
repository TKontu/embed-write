"""MV-137: do 256 or 128 dimensions of BGE-M3 carry our own roles as well as all 1,024 (row MV-137 of
docs/todo-09-corpus.md, frozen by D-166; D-034, G-03.5)?

The row is the specification. Input: MV-92's stored vectors of MV-84's 6,037 sentences, and the roles on which both
readers of MV-134 agree. Baseline C: the vector at length 1 without the mean of its document. Arms D256 and D128: the
first principal components of C. In each of the five folds the axes are fitted on the training documents alone, and a
held-out sentence is compared only with sentences of those documents, in the same axes. LLM-built and provisional; not a
pass of G-03; no flag, gate or default changes.

Callers, its own command line (unwired by design until G-03). CPU only, no network, no encoder::

    python -m experiments.d166_short_vectors freeze | verify-freeze [--allow-step2] | evaluate

Reused by import, not copied: BM-08's axes, environment, readings and smallest arm (``public_transforms``);
BM-06's unit vectors, macro-F1, neighbours, P@5 and run files (``public_encoders``); BM-04's position and length columns,
centring and draws (``public_roles``); BM-05's fit; MV-134's label rule; MV-135's reader of a digest in a record; the
guard of ``test_half``. Their functions with five fixed labels are written again here for nine.

``freeze`` and ``verify-freeze`` hash the input files and read a shape and the keys of the tables: no vector, label or text.

Memory: 6,037 x 1,024 in float64 (50 MB) and the copies of one fold at a time.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import NamedTuple
import zipfile

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_g03_embedding_discovery as g03
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d132_definition_round as d132
from experiments import d159_mv135_retrain as mv135
from experiments import d159_relabel as rl
from experiments import move_tagger_multi as mtm
from experiments import preregistration
from experiments import public_encoders as pe
from experiments import public_roles as pr
from experiments import public_roles_fit as fit
from experiments import public_transforms as pt
from service import network_guard

ROW, GATE, DECISION, VERSION = 'MV-137', 'd166_short_vectors', 'D-166', 'short-vectors-v1'
REPO = Path(__file__).resolve().parent.parent


class At(NamedTuple):
    """Every place this row reads or writes."""
    out: Path
    record: Path
    moves: Path          # the folders of MV-92, MV-84, MV-134, MV-40 and MV-33
    mv92_record: Path    # the tracked record of MV-92's freeze
    labels_record: Path  # MV-134's results record, read as it stands on origin/main


PRODUCTION = At(out=d132.MOVES / 'mv137-r313', record=preregistration.DEFAULT_ROOT / f'{GATE}.json', moves=d132.MOVES,
                mv92_record=preregistration.DEFAULT_ROOT / f'{g03.GATE}.json',
                labels_record=REPO / 'docs' / mv135.TABLE_RECORD)
VECTORS, TIMINGS, MV92 = 'mv92-r313/vectors.npz', 'mv92-r313/timings.json', 'mv92-r313/freeze.json'
STORED, SECTIONS = 'mv84-r313/table_compat.jsonl', 'mv84-r313/sections_compat.jsonl'
TABLE = 'mv134-r313/table-discovery.jsonl'
INPUTS = (VECTORS, TIMINGS, MV92, STORED, SECTIONS, TABLE, 'mv40-r313/freeze.json', 'mv33-r313/freeze.json')
RESULTS = 'results.json'

# --- the rules ----------------------------------------------------------------------------------------------------

ARRAY, SENTENCES, DOCUMENTS, FOLDS, DIMS = 'bge_m3_indep', 6037, 24, 5, 1024
AGREED = 4165  # sentences with one role, as MV-134's merged record says
BASE, KEPT = 'C', {a: pt.KEPT[a] for a in ('D256', 'D128')}
SEED, THREADS = 137001, 4
ENVIRONMENT = {'numpy': pe.VERSIONS['cpu']['numpy'], 'threads': [str(THREADS)] * 3}
CONSEQUENCES = (
    'the smallest arm that keeps the role on both tasks is the candidate size for the exemplar index (EX-01) and is named '
    'with G-03.5; no other size without a new row',
    "no arm keeps the role on both tasks: BM-08's candidate is dropped for our own text and the index keeps 1,024; no other "
    'size without a new row')
ARM_RULES = {
    BASE: 'the stored vector scaled to length 1, then the mean of its own document removed (over all its stored sentences)',
    'D256': "in each fold: the first 256 principal components of C's vectors, axes and mean fitted on all stored sentences "
            'of the training documents, with or without an agreed role; held-out sentences are placed in the same axes',
    'D128': 'the same with the first 128'}
RULES = {
    'task1': "macro-F1 over the held-out sentences of all five folds together; BM-05's fit on position, length and the vector, "
             'fitted on the training documents',
    'task2': 'P@5: the five nearest sentences by cosine among the training documents of the same fold, in the same axes; the '
             'share with the same role',
    'difference': 'arm minus C, unrounded; a difference or interval end that is no finite number refuses',
    'readings, tried in this order': {
        pe.NOT_CONVERGED: "task 1 only: in any fold, the arm's fit or C's",
        pt.KEPT_READINGS[0]: 'the 95 % interval lies wholly above -0.03',
        pt.KEPT_READINGS[1]: 'the difference is -0.03 or lower and the interval is below 0',
        pt.KEPT_READINGS[2]: 'otherwise'},
    'leads_to': list(CONSEQUENCES)}
CHOICES = {
    'position': "BM-04's 45 columns with the section in the place of the abstract: place from the start and from the end (0 to "
                '8, then 9 and more), fifth, sentences of the section (1 to 14, then 15 and more), words in quintiles. The '
                'section is the stored one, with the sentences that stand in no table',
    'length': 'whitespace words; the quintiles are cut on the training sentences of the fold, as BM-04 does',
    'agreed_sentences': 'the fit, the pool and the read sentences are those with one role; the others count only for the mean '
                        'of their document and for the axes (MV-92 took its pool in the same way)',
    'labels': 'the nine stored roles, other included, in every fold; equal scores go to the first in the stored order',
    'a_role_that_a_fold_lacks': 'no rule changes: the fit keeps nine labels, the figure is taken over all folds together, and a '
                                'role never predicted, or absent from a draw, counts 0 in the plain mean of nine (BM-06)',
    'macro_f1_of_one_fold': 'beside only: also the plain mean of nine, so a role that the fold lacks counts 0',
    'draws': f'default_rng({SEED}).integers(0, n, (2000, n)) over the n documents in the order of the table; quantiles 0.025 '
             'and 0.975',
    'seed': 'the number of the row, as MV-134 and MV-135 chose theirs',
    'ties': f'cosines equal after rounding to {pe.TIE_DECIMALS} decimals; the earlier sentence of the table comes first (BM-06)',
    'same_text': 'a training sentence with the text of a read sentence stays in the pool, because the row names all training '
                 'documents; such read sentences are counted',
    'task1_vectors': "the vectors as the arm gives them, not scaled to length 1 again; every column standardised on the fold's "
                     'training sentences (BM-08)',
    'zero_vectors': f'in task 2 a vector of an arm shorter than {pe.ZERO} counts as zero: its cosines are 0, and it is counted '
                    '(BM-06)',
    'equal_variances': f'if the variances on both sides of a cut differ by no more than {pt.TIED} times the largest, the arm is '
                       'not defined and evaluate refuses (BM-08)',
    'index_bytes': 'bare float32 vectors of all stored sentences; the axes and the mean that a shortened index needs stand apart',
    'number_format': 'vectors stored in float32, all arithmetic in float64, numpy.linalg.eigh of the covariance with n - 1',
    'threads': f'{THREADS}; evaluate refuses another number or another numpy, because the last digits depend on both'}


def _refuse(text: str) -> SystemExit:
    return SystemExit(f'refused: {text}')


def read(contrast: dict, converged: bool) -> tuple:
    """The readings of one arm, task 1 then task 2, by BM-08's bars and order."""
    one, two = contrast['task1'], contrast['task2']
    return (pt.kept_reading(one['difference'], one['interval'], converged), pt.kept_reading(two['difference'], two['interval']))


def leads_to(readings: dict) -> tuple:
    """The smallest arm that keeps the role on both tasks, or None, and what follows."""
    smallest = pt.smallest_kept(readings)
    return smallest, CONSEQUENCES[smallest is None]


def draw_weights(n) -> np.ndarray:
    """How often each document is drawn, one row for each draw (BM-04's draws, this row's seed)."""
    return np.stack(pr._boot_weights(range(n), n, SEED, pe.DRAWS))


def index_bytes(sentences) -> dict:
    return {arm: {'vector': 4 * k, 'vectors': 4 * k * sentences, 'axes': 0 if arm == BASE else 4 * 1024 * (k + 1)}
            for arm, k in {BASE: 1024, 'D256': 256, 'D128': 128}.items()}


def axes(X) -> tuple:
    """From the vectors of the training documents alone: their mean, the matrix of each arm, the share of the variance."""
    mean, values, E = pt.principal(X)
    for k in KEPT.values():
        if not values[k - 1] - values[k] > pt.TIED * values[0]:
            raise _refuse(f'directions {k} and {k + 1} have equal variance: the arm is not defined')
    return mean, {a: E[:k].T for a, k in KEPT.items()}, {a: float(values[:k].sum() / values.sum()) for a, k in KEPT.items()}


# --- the input ----------------------------------------------------------------------------------------------------

_KEY = ('doc', 'section', 'sentence', 'fold')


def keys(path) -> list:
    """(document, section, sentence, fold) of each row. Every other field is dropped while the line is parsed."""
    with Path(path).open(encoding='utf-8') as fh:
        rows = [json.loads(line, object_pairs_hook=lambda its: {k: v for k, v in its if k in _KEY}) for line in fh]
    return [tuple(r[k] for k in _KEY) for r in rows]


def _header(path) -> tuple:
    """Shape, order and type of the array, from its header; no value is read."""
    with zipfile.ZipFile(path) as held:
        if f'{ARRAY}.npy' not in held.namelist():
            raise _refuse(f'{path} has no array {ARRAY}')
        with held.open(f'{ARRAY}.npy') as fh:
            np.lib.format.read_magic(fh)
            return np.lib.format.read_array_header_1_0(fh)


def _chain(at, sha) -> None:
    """The order of the vectors is that of MV-84's table: MV-92's record names its freeze, the freeze names the table, the
    sections and the code that gave row i of the table the vector i, and its timings name the freeze and the vectors."""
    frozen, timings = pe._load_json(at.moves / MV92), pe._load_json(at.moves / TIMINGS)
    if not sha[MV92] == timings.get('freeze_sha256') == pe._load_json(at.mv92_record).get('freeze_sha256'):
        raise _refuse("MV-92's freeze is not the one its record and its timings name")
    if timings.get('vectors_npz_sha256') != sha[VECTORS]:
        raise _refuse('vectors.npz is not the file that MV-92 wrote')
    for name in (STORED, SECTIONS):
        if frozen['upstream_sha256']['mv84'][Path(name).name] != sha[name]:
            raise _refuse(f"{Path(name).name} is not the file of MV-92's freeze")
    if frozen['code_sha256'] != g03._code_hashes():
        raise _refuse('the code that ordered the vectors has changed')


def labels_digest(at) -> str:
    """The sha256 of MV-134's table, from its results record on ``origin/main``."""
    text = rl._main_bytes(at.labels_record)
    if text is None:
        raise _refuse(f'{Path(at.labels_record).name} does not stand on origin/main')
    return mv135.pinned(text.decode('utf-8'), [Path(TABLE).name])[Path(TABLE).name]


def inputs(at) -> dict:
    """Hashes, shape, keys and isolation. No vector, no label and no text."""
    missing = [f for f in INPUTS if not (at.moves / f).is_file()]
    if missing:
        raise _refuse(f'{at.moves} lacks {missing}')
    sha = {f: pr.sha256(at.moves / f) for f in INPUTS}
    _chain(at, sha)
    if labels_digest(at) != sha[TABLE]:
        raise _refuse(f'{Path(TABLE).name} is not the file that the merged record of MV-134 names')
    table = keys(at.moves / TABLE)
    isolation = d132.check_isolation(at.moves, {r[0] for r in table})
    if table != keys(at.moves / STORED):
        raise _refuse('the label table does not hold the sentences of MV-84 in their order')
    if len({r[:3] for r in table}) != len(table):
        raise _refuse('a sentence stands twice in the table')
    fold_of = {}
    for doc, _, _, fold in table:
        if fold_of.setdefault(doc, fold) != fold:
            raise _refuse('a document stands in two folds')
    if len(fold_of) != DOCUMENTS:
        raise _refuse(f'{len(fold_of)} documents, not {DOCUMENTS}')
    if set(fold_of.values()) != set(range(FOLDS)):
        raise _refuse(f'the folds are not 0 to {FOLDS - 1}')
    shape, fortran, kind = _header(at.moves / VECTORS)
    if (shape, fortran, kind) != ((SENTENCES, DIMS), False, np.dtype(np.float32)) or len(table) != SENTENCES:
        raise _refuse(f'{ARRAY} is {shape} {kind} for {len(table)} sentences, not {(SENTENCES, DIMS)} in float32')
    folds = {str(k): {'documents': sum(f == k for f in fold_of.values()), 'sentences': sum(r[3] == k for r in table)}
             for k in range(FOLDS)}
    return {'sha256': sha, 'isolation': isolation,
            'counts': {'sentences': len(table), 'documents': len(fold_of), 'folds': folds}}


def load_rows(at) -> list:
    """Step 2: each stored sentence in the order of the table, with its place, its length and its agreed role, or -1."""
    sections = {(s['doc'], s['section']): d132._frames(s) for s in d132.load_rows(at.moves / SECTIONS)}
    rows = []
    for r in d132.load_rows(at.moves / TABLE):
        texts, i, cell = sections.get((r['doc'], r['section'])), r['sentence'], r.get('role')
        if texts is None:
            raise _refuse('a sentence names a section that is not there')
        if not 0 <= i < len(texts):
            raise _refuse('a sentence lies outside its section')
        if not mv135._follows_the_rule('role', cell):
            raise _refuse("a role does not follow MV-134's label rule")
        role = rl.agreed(cell)
        rows.append({'doc': r['doc'], 'fold': r['fold'], 'i': i, 'n': len(texts), 'text': texts[i],
                     'words': len(texts[i].split()), 'role': -1 if role is None else d132.NAMES.index(role)})
    return rows


def load_vectors(at) -> np.ndarray:
    with np.load(at.moves / VECTORS) as held:
        V = held[ARRAY]
    if not np.isfinite(V).all():
        raise _refuse('a stored vector is not finite')
    return V


# --- freeze -------------------------------------------------------------------------------------------------------

def code_hashes() -> dict:
    """Every file of this repository whose functions run in ``evaluate`` (a test traces it)."""
    modules = (cl, d132, fit, g03, mtm, mv122, mv135, network_guard, pe, pr, pt, rl)
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {str(f.resolve().relative_to(REPO)): pr.sha256(f) for f in sorted(files)}


def step2_commands(at) -> dict:
    record = {}
    for name in ('record', 'mv92_record', 'labels_record'):
        record[name] = Path(getattr(at, name))
        with contextlib.suppress(ValueError):
            record[name] = record[name].resolve().relative_to(REPO)
    where = ' '.join(f"--{k.replace('_', '-')} {v}" for k, v in {**at._asdict(), **record}.items())

    def cmd(n, minutes, what):
        return (f'/work/gpuqueue/bin/gq run -c cpu:{n} -e {minutes}m -n "embed-write MV-137 step 2 {what} (thread cap {n})" '
                f'-- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} '
                f'MKL_NUM_THREADS={n} {pe.CPU_PYTHON} -m experiments.{GATE} {what} {where}')
    return {'verify_freeze': cmd(2, 2, 'verify-freeze'), 'evaluate': cmd(THREADS, 3, 'evaluate')}


def _pinned(at) -> dict:
    got = inputs(at)
    return json.loads(json.dumps({
        'row': ROW, 'gate': GATE, 'decision': DECISION, 'version': VERSION,
        'basis': 'LLM-built and provisional; the reference is two local readers agreeing; no person checked a label; not a pass '
                 'of G-03',
        'axes_fitted_on_a_real_vector': 0, 'role_labels_opened': 0, 'gpu_runs': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0,
        'counts': got['counts'], 'isolation': got['isolation'], 'array': {'name': ARRAY, 'shape': [SENTENCES, DIMS]},
        'agreed': AGREED, 'roles': d132.NAMES, 'arms': ARM_RULES, 'base': BASE, 'kept': KEPT, 'rules': RULES,
        'choices': CHOICES, 'largest_loss': pt.LARGEST_LOSS, 'tied': pt.TIED, 'seed': SEED, 'draws': pe.DRAWS, 'k': pe.K,
        'fit': {'l2': pe.L2, 'gradient': fit.TOL, 'max_iterations': fit.MAX_ITER}, 'environment': ENVIRONMENT,
        'step2_commands': step2_commands(at), 'inputs_sha256': got['sha256'], 'code_sha256': code_hashes()}))


def freeze(at=PRODUCTION) -> dict:
    """Write ``freeze.json`` and the run record. Hashes, counts and rules; nothing is fitted."""
    out = Path(at.out)
    if (out / RESULTS).exists():
        raise _refuse('a step 2 output exists; the freeze stands')
    body = _pinned(at)
    out.mkdir(mode=0o700, exist_ok=True)
    pe._write_json(out / 'freeze.json', body)
    digest = pr.sha256(out / 'freeze.json')
    pe._write_json(at.record, pe._record(digest, body))
    return {'freeze_sha256': digest, 'record_sha256': pr.sha256(at.record)}


def verify_freeze(at=PRODUCTION, allow_step2=False) -> dict:
    out, record = Path(at.out), Path(at.record)
    frozen = pe._load_json(out / 'freeze.json')
    digest = pr.sha256(out / 'freeze.json')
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
    return {'ok': True, 'row': ROW, 'freeze_sha256': digest, 'record_sha256': pr.sha256(record), 'files': sorted(present)}


# --- evaluate -----------------------------------------------------------------------------------------------------

def evaluate(at=PRODUCTION, merged=pe.merged_on_main) -> dict:
    """Figures, intervals and readings of both tasks, once."""
    digest = verify_freeze(at, allow_step2=True)['freeze_sha256']
    if not merged(at.record):
        raise _refuse('the run record is not on origin/main as it stands here (fetch first, if it was just merged)')
    target = Path(at.out) / RESULTS
    if target.exists():
        raise _refuse('already evaluated')
    if pt.environment() != ENVIRONMENT:
        raise _refuse(f'evaluate needs {ENVIRONMENT}, got {pt.environment()}')
    with network_guard.guard_sockets(network_guard.NetworkPolicy()):
        return _evaluate(at, digest, target)


def _labels(A, B, y) -> tuple:
    """BM-05's fit on the training rows A; the role it gives each held-out row B, and how it ended."""
    A, B = pr._std(A, B)
    W, b, info = fit.minimise(A, y, len(d132.NAMES), pe.L2, fit.MAX_ITER)
    return (B @ W + b).argmax(axis=1), info


def _evaluate(at, digest, target) -> dict:
    rows = load_rows(at)
    role, fold = (np.array([r[k] for r in rows]) for k in ('role', 'fold'))
    agreed = np.flatnonzero(role >= 0)
    if len(agreed) != AGREED:
        raise _refuse(f'{len(agreed)} sentences have an agreed role, not {AGREED}')
    X = pr.centre(pe.unit(load_vectors(at))[0], [r['doc'] for r in rows])
    arms = (BASE, *KEPT)
    said, alone = ({a: np.full(len(rows), -1) for a in arms} for _ in range(2))
    near = {a: np.full((len(rows), pe.K), -1) for a in arms}
    fits, zero = ({a: {} for a in arms} for _ in range(2))
    shares, same_text = {}, 0

    for k in range(FOLDS):
        learn = fold != k  # the training documents: nothing of fold k reaches the axes, the fit or the pool
        train, held = agreed[learn[agreed]], agreed[~learn[agreed]]
        mean, M, shares[str(k)] = axes(X[learn])
        place_train, place_held = pr.arm_a([rows[i] for i in train], [rows[i] for i in held])
        pool_texts = {rows[i]['text'] for i in train}
        same_text += sum(rows[i]['text'] in pool_texts for i in held)
        for a in arms:
            A, B = (X[some] if a == BASE else (X[some] - mean) @ M[a] for some in (train, held))
            said[a][held], info = _labels(np.hstack([place_train, A]), np.hstack([place_held, B]), role[train])
            alone[a][held], alone_info = _labels(A, B, role[train])
            (P, short_pool), (Q, short_held) = pe.unit(A), pe.unit(B)
            near[a][held] = train[pe.neighbours(Q, P)]
            fits[a][str(k)] = {'with_position_and_length': info, 'vectors_alone': alone_info}
            zero[a][str(k)] = short_pool, short_held

    documents = list(dict.fromkeys(r['doc'] for r in rows))
    home = np.array([documents.index(r['doc']) for r in rows])[agreed]
    n, y, roles = len(documents), role[agreed], len(d132.NAMES)
    sizes, W = np.bincount(home, minlength=n), draw_weights(n)

    def by_document(labels) -> np.ndarray:
        C = np.zeros((n, roles, roles))
        np.add.at(C, (home, y, labels[agreed]), 1)
        return C

    def share(hit, some):
        return float(hit[some].mean() / pe.K) if some.any() else None
    figures, draws, predictions = {}, {}, {}
    for a in arms:
        C, hit = by_document(said[a]), pe.hits(near[a][agreed], role, y)
        hits = np.bincount(home, hit, minlength=n)
        total = C.sum(0)
        f1, count = pe.role_f1(total), total.sum(1)
        converged = all(f['with_position_and_length']['converged'] for f in fits[a].values())
        in_fold = {str(k): fold[agreed] == k for k in range(FOLDS)}
        figures[a] = {
            'converged': converged, 'fits': fits[a],
            'zero_vectors': dict(zip(('pool', 'read'), (sum(x) for x in zip(*zero[a].values())))),
            'task1': {'macro_f1': float(pe.macro_f1(total))}, 'task2': {'p_at_5': float(pe._share(hits.sum(), sizes.sum()))},
            'beside': {
                'vectors_alone': {'macro_f1': float(pe.macro_f1(by_document(alone[a]).sum(0)))},
                'folds': {k: {'read_sentences': int(some.sum()), 'p_at_5': share(hit, some),
                              'macro_f1': float(pe.macro_f1(C[np.unique(home[some])].sum(0)))} for k, some in in_fold.items()},
                'roles': {name: {'read_sentences': int(count[i]), 'f1': float(f1[i]), 'p_at_5': share(hit, y == i),
                                 'recall': float(total[i, i] / count[i]) if count[i] else None}
                          for i, name in enumerate(d132.NAMES)}}}
        draws[a] = {'macro_f1': pe.macro_f1(np.tensordot(W, C, 1)), 'p_at_5': pe._share(W @ hits, W @ sizes)}
        predictions[a] = {'roles': said[a][agreed].tolist(), 'vectors_alone': alone[a][agreed].tolist(),
                          'neighbours': near[a][agreed].tolist()}

    readings, pairs = {}, {}
    for a in KEPT:
        got = {task: {'difference': figures[a][task][key] - figures[BASE][task][key],
                      'interval': pr._q((draws[a][key] - draws[BASE][key]).tolist())}
               for task, key in (('task1', 'macro_f1'), ('task2', 'p_at_5'))}
        pairs[a] = read(got, figures[a]['converged'] and figures[BASE]['converged'])
        for task, reading in zip(got, pairs[a]):
            got[task]['reading'] = reading
        readings[f'{a} minus {BASE}'] = got
    smallest, follows = leads_to(pairs)
    result = {'row': ROW, 'freeze_sha256': digest,
              'basis': 'two local readers agreeing on private text (MV-134); LLM-built, no person checked a label',
              'read_sentences': len(agreed), 'read_documents': len(set(home.tolist())), 'draws': pe.DRAWS, 'seed': SEED,
              'environment': pt.environment(), 'readings': readings, 'smallest_that_keeps_the_role': smallest,
              'leads_to': follows, 'share_of_the_variance': shares, 'index_bytes': index_bytes(len(rows)),
              'same_text_in_the_pool': same_text, 'arms': figures}
    pe._write_json(target, {**result, 'predictions': predictions})
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    commands = {'freeze': freeze, 'verify-freeze': verify_freeze, 'evaluate': evaluate}
    for name in commands:
        p = sub.add_parser(name)
        for field, default in PRODUCTION._asdict().items():
            p.add_argument(f"--{field.replace('_', '-')}", type=Path, default=default)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true')
    a = ap.parse_args(argv)
    extra = {'allow_step2': a.allow_step2} if a.command == 'verify-freeze' else {}
    print(json.dumps(commands[a.command](At(*(getattr(a, f) for f in At._fields)), **extra), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
