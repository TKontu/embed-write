"""BM-05: fit the frozen public-role probe to its gradient tolerance on train."""

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from experiments import epistemic_corpus, public_roles
from experiments.moves_inventory import kappa
from experiments.placement_recovery import _fit_softmax
from experiments.public_roles import (
    ENCODER_FILES, LABELS, MODEL_DIR, _arms, boot_kappa, centre, load_split, recall, rows_of, sha256,
)
from experiments.zone_probe import fit_predict


TOL = 1e-5
MAX_ITER = 20_000
SEED = 91000104


def _objective(X, y, theta, l2):
    """Mean negative log likelihood, penalising weights but leaving the final bias row free."""
    W = theta[:-1]
    scores = X @ W + theta[-1]
    scores -= scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    normaliser = exp_scores.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = np.mean(np.log(normaliser[:, 0]) - scores[rows, y]) + (l2 / 2) * np.sum(W * W)
    residual = exp_scores / normaliser
    residual[rows, y] -= 1
    residual /= len(y)
    grad = np.vstack((X.T @ residual + l2 * W, residual.sum(axis=0)))
    return float(loss), grad


def _diagnostics(loss, grad, iterations):
    size = float(np.abs(grad).max())
    return {'converged': size <= TOL, 'iterations': iterations, 'objective': loss, 'gradient_max': size}


def _direction(grad, history):
    """L-BFGS two-loop recursion with a scalar initial inverse Hessian."""
    q = grad.copy()
    alphas = []
    for step, change, rho in reversed(history):
        alpha = rho * np.vdot(step, q)
        alphas.append(alpha)
        q -= alpha * change
    if history:
        step, change, _ = history[-1]
        q *= np.vdot(step, change) / np.vdot(change, change)
    for (step, change, rho), alpha in zip(history, reversed(alphas)):
        q += step * (alpha - rho * np.vdot(change, q))
    return -q


def minimise(X, y, classes, l2=0.01, max_iter=MAX_ITER):
    """Fit on already-standardised features. Count accepted steps and test the full gradient."""
    theta = np.zeros((X.shape[1] + 1, classes))
    loss, grad = _objective(X, y, theta, l2)
    history = deque(maxlen=10)
    iterations = 0
    while iterations < max_iter and np.abs(grad).max() > TOL:
        direction = _direction(grad, history)
        slope = np.vdot(grad, direction)
        if slope >= 0:
            direction = -grad
            slope = -np.vdot(grad, grad)
        length = 1.0
        for _ in range(60):
            step = length * direction
            candidate = theta + step
            new_loss, new_grad = _objective(X, y, candidate, l2)
            if new_loss <= loss + 1e-4 * length * slope:
                break
            length *= 0.5
        else:
            break
        change = new_grad - grad
        curvature = np.vdot(step, change)
        if curvature > 0:
            history.append((step, change, 1.0 / curvature))
        theta, loss, grad = candidate, new_loss, new_grad
        iterations += 1
    return theta[:-1], theta[-1], _diagnostics(loss, grad, iterations)


def reading(fits, kappa_b, diff, lower):
    if not all(fits[arm]['converged'] for arm in 'ABC'):
        return 'not decided: the fit did not converge'
    if kappa_b >= 0.50 and diff >= 0.10 and lower is not None and lower > 0:
        return 'the converged probe carries role on human labels'
    if kappa_b < 0.30:
        return 'the converged probe does not recover the human label'
    if kappa_b >= 0.30 and diff < 0.05:
        return 'on abstracts the vectors add nothing to position and length'
    return 'not decided'


def _unchanged(X, y, Xdev, standard_train, standard_dev):
    # fit_predict returns only labels. Replay its deterministic optimiser on train for diagnostics.
    pred = fit_predict(X, y, Xdev, len(LABELS))
    W, b = _fit_softmax(standard_train, y, classes=len(LABELS))
    if not np.array_equal(pred, (standard_dev @ W + b).argmax(axis=1)):
        raise RuntimeError('diagnostic replay disagrees with fit_predict')
    loss, grad = _objective(standard_train, y, np.vstack((W, b)), 0.01)
    return [LABELS[i] for i in pred], _diagnostics(loss, grad, 400)


def _figures(preds, rows, bootstrap=False):
    labels = [r['label'] for r in rows]
    if bootstrap:
        fig = boot_kappa(preds, labels, [r['abs'] for r in rows], SEED, diff=('C', 'A'))
    else:
        fig = {arm: {'kappa': kappa(p, labels)} for arm, p in preds.items()}
        fig['C-A'] = {'kappa': fig['C']['kappa'] - fig['A']['kappa']}
    return {'figures': fig, 'recall': {a: recall(p, labels) for a, p in preds.items()}, 'predictions': preds}


def _experiment(out, model_dir):
    rows = {s: rows_of(load_split(out / f'{s}.jsonl')) for s in public_roles.SPLITS}
    embedder = epistemic_corpus.bge_m3(model_dir)
    vectors = {}
    for split, items in rows.items():
        print(f'Encoding {split} ({len(items)} sentences)', flush=True)
        raw = epistemic_corpus.vectors(embedder, [r['text'] for r in items])
        vectors[split] = centre(raw, [r['abs'] for r in items])
        del raw
    del embedder
    dev_arms = _arms(rows['train'], rows['dev'], vectors['train'], vectors['dev'])
    test_arms = {a: pair[1] for a, pair in
                 _arms(rows['train'], rows['test'], vectors['train'], vectors['test']).items()}
    del vectors
    y = np.array([LABELS.index(r['label']) for r in rows['train']])
    dev_preds = {name: {} for name in ('0.01', '0.001', '0.1', 'fit_predict')}
    fits = {name: {} for name in dev_preds}
    test_preds = {}
    for arm, (X, Xdev) in dev_arms.items():
        print(f'Fitting arm {arm}', flush=True)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        train = (X - mu) / sd
        dev = (Xdev - mu) / sd
        for l2 in (0.01, 0.001, 0.1):
            W, b, info = minimise(train, y, len(LABELS), l2)
            fits[str(l2)][arm] = info
            dev_preds[str(l2)][arm] = [LABELS[i] for i in (dev @ W + b).argmax(axis=1)]
            if l2 == 0.01:
                test = (test_arms[arm] - mu) / sd
                test_preds[arm] = [LABELS[i] for i in (test @ W + b).argmax(axis=1)]
        dev_preds['fit_predict'][arm], fits['fit_predict'][arm] = _unchanged(X, y, Xdev, train, dev)
    dev = {name: _figures(preds, rows['dev'], bootstrap=name == '0.01') for name, preds in dev_preds.items()}
    figures = dev['0.01']['figures']
    return {'fits': fits, 'dev': dev, 'test': _figures(test_preds, rows['test']),
            'reading': reading(fits['0.01'], figures['B']['kappa'], figures['C-A']['kappa'],
                               figures['C-A']['interval'][0])}


def run(out=public_roles.OUT, model_dir=MODEL_DIR):
    out, model_dir = Path(out), Path(model_dir)
    target = out / 'fit.json'
    if target.exists():
        raise SystemExit('refused: fit.json exists')
    data_hashes = {s: sha256(out / f'{s}.jsonl') for s in public_roles.SPLITS}
    if data_hashes != public_roles.SHA256:
        raise SystemExit('refused: data sha256 differs from BM-04')
    freeze = out / 'freeze.json'
    encoder_hashes = {name: sha256(model_dir / name) for name in ENCODER_FILES}
    if encoder_hashes != json.loads(freeze.read_text())['encoder_sha256']:
        raise SystemExit('refused: encoder sha256 differs from freeze.json')
    # Reserve the one read before encoding. An interrupted read leaves the reservation in place.
    with target.open('x', encoding='utf-8') as output:
        result = {'row': 'BM-05', 'files_sha256': data_hashes, 'encoder_sha256': encoder_hashes,
                  'freeze_sha256': sha256(freeze), 'module_sha256': sha256(__file__),
                  'public_roles_sha256': sha256(public_roles.__file__),
                  'gradient_tolerance': TOL, 'max_iterations': MAX_ITER,
                  'bootstrap_seed': SEED, 'bootstrap_draws': public_roles.DRAWS}
        result.update(_experiment(out, model_dir))
        json.dump(result, output, indent=1, allow_nan=False)
        output.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.add_argument('--out', type=Path, default=public_roles.OUT)
    args = parser.parse_args()
    run(args.out)
    print(f'Wrote {args.out / "fit.json"}')

