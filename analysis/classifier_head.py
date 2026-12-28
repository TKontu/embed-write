"""PT-02 move classifier head on sentence embeddings (lazy NumPy with pure-stdlib fallback).

Two models over per-sentence vectors (invariant I2: sentence-level vectors only;
``service.vectors.LevelVector`` inputs must have ``Level.SENTENCE`` or raise
``CrossLevelError``):
- "logreg": multinomial logistic regression (softmax, L2, mini-batch gradient descent);
- "mlp": one hidden tanh layer feeding a softmax output.
Both are deterministic for a fixed seed (random.Random(seed) for init and batch order).
NumPy is imported lazily inside fit()/predict_proba() (invariant I9: no top-level numpy/torch/
transformers/onnxruntime import), falling back to the exact pure-stdlib implementation when
unavailable.

Rows come from analysis.training_set.build_training_set: (node_id, document_id, label, source).
evaluate() reports macro-F1 over every label seen in train or held-out, so a held-out label the
model never saw contributes F1 0.

Production callers: ``analysis/calibration.py``, ``analysis/onnx_export.py``,
``analysis/distill_scheduler.py``, ``analysis/context_features.py``, and
``analysis/register_classifier.py``.
Scale: ``predict_proba()`` streams ``rows`` in chunks of ``predict_batch_size`` (default 4096) so
peak inference matrix memory is O(predict_batch_size x dim) instead of O(N x dim); verified on
100,000 synthetic sentences. Training memory is O(examples x dim) float64 matrix plus
O(dim x labels) weights; only labelled nodes' vectors are loaded (``load_vectors`` streams JSONL).
"""

import argparse
import itertools
import json
import math
import numbers
import random
import sys

from analysis.label_store import CandidateLabelStore
from analysis.training_set import build_training_set, load_document_map
from service.vectors import CrossLevelError, Level, LevelVector


def _lookup(vectors, node_id):
    if callable(vectors):
        vector = vectors(node_id)
    else:
        vector = vectors.get(node_id)
    if vector is None:
        raise ValueError(f"node {node_id!r} has no vector")
    if isinstance(vector, LevelVector):
        if vector.level is not Level.SENTENCE:
            raise CrossLevelError(
                f"node {node_id!r} vector must be sentence-level (I2), got {vector.level.value!r}"
            )
        return list(vector.values)
    out = []
    for x in vector:
        if isinstance(x, bool) or type(x).__name__ == "bool_" or not isinstance(x, numbers.Real):
            raise ValueError(f"node {node_id!r} vector contains non-numeric element {x!r}")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError(f"node {node_id!r} vector contains non-finite value {x!r}")
        out.append(fx)
    return out


def _matrix(rows, vectors, dim=None):
    xs = []
    for row in rows:
        vector = _lookup(vectors, row[0])
        if dim is None:
            dim = len(vector)
        if len(vector) != dim or dim == 0:
            raise ValueError(f"node {row[0]!r} vector has dimension {len(vector)}, expected {dim}")
        xs.append(vector)
    return xs, dim


def _try_import_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _softmax_np(np, z):
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _affine(w, b, x):
    return [bj + sum(wi * xi for wi, xi in zip(wj, x)) for wj, bj in zip(w, b)]


class _Model:
    kind = None

    def __init__(self, *, seed=0, epochs=200, learning_rate=0.5, l2=1e-4, batch_size=32,
                 hidden=16, _use_numpy=True):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be a non-bool int, got {seed!r}")
        for name, val in (("epochs", epochs), ("batch_size", batch_size), ("hidden", hidden)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a non-bool int >= 1, got {val!r}")
        if (isinstance(learning_rate, bool)
                or not isinstance(learning_rate, (int, float))
                or not math.isfinite(learning_rate)
                or learning_rate <= 0):
            raise ValueError(
                f"learning_rate must be a finite number > 0, got {learning_rate!r}"
            )
        if (isinstance(l2, bool)
                or not isinstance(l2, (int, float))
                or not math.isfinite(l2)
                or l2 < 0):
            raise ValueError(f"l2 must be a finite number >= 0, got {l2!r}")
        self.seed, self.epochs, self.learning_rate = seed, epochs, learning_rate
        self.l2, self.batch_size, self.hidden = l2, batch_size, hidden
        self._use_numpy = _use_numpy
        self.labels, self.dim, self.params = [], None, None

    def fit(self, rows, vectors):
        if not rows:
            raise ValueError("cannot fit on an empty training set")
        xs, self.dim = _matrix(rows, vectors)
        self.labels = sorted({row[2] for row in rows})
        index = {label: i for i, label in enumerate(self.labels)}
        ys = [index[row[2]] for row in rows]
        rng = random.Random(self.seed)
        self._init(rng)
        order = list(range(len(xs)))
        np = _try_import_numpy() if self._use_numpy else None
        if np is not None:
            self._fit_numpy(np, xs, ys, rng, order)
            return self
        for _ in range(self.epochs):
            rng.shuffle(order)
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                self._step([xs[i] for i in batch], [ys[i] for i in batch])
        return self

    def predict_proba(self, rows, vectors, *, predict_batch_size=4096):
        if self.params is None or self.dim is None:
            raise ValueError("model must be fitted before predict_proba")
        if (isinstance(predict_batch_size, bool)
                or not isinstance(predict_batch_size, int)
                or predict_batch_size < 1):
            raise ValueError(
                f"predict_batch_size must be a non-bool int >= 1, got {predict_batch_size!r}"
            )
        np = _try_import_numpy() if self._use_numpy else None
        weights = self._prepare_weights_numpy(np) if np is not None else None
        probs = []
        row_iter = iter(rows)
        while True:
            chunk_rows = list(itertools.islice(row_iter, predict_batch_size))
            if not chunk_rows:
                break
            xs, _ = _matrix(chunk_rows, vectors, self.dim)
            if np is not None:
                probs.extend(self._predict_proba_numpy(np, xs, weights=weights))
            else:
                probs.extend(self._forward(x)[-1] for x in xs)
        return probs

    def predict(self, rows, vectors, *, predict_batch_size=4096):
        return [self.labels[max(range(len(p)), key=p.__getitem__)]
                for p in self.predict_proba(rows, vectors, predict_batch_size=predict_batch_size)]

    def to_dict(self):
        return {"kind": self.kind, "labels": self.labels, "dim": self.dim,
                "params": self.params,
                "config": {"seed": self.seed, "epochs": self.epochs,
                           "learning_rate": self.learning_rate, "l2": self.l2,
                           "batch_size": self.batch_size, "hidden": self.hidden}}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)


class LogisticRegression(_Model):
    kind = "logreg"

    def _init(self, rng):
        k = len(self.labels)
        self.params = {"w": [[0.0] * self.dim for _ in range(k)], "b": [0.0] * k}

    def _forward(self, x):
        return [_softmax(_affine(self.params["w"], self.params["b"], x))]

    def _step(self, bx, by):
        w, b = self.params["w"], self.params["b"]
        k, n = len(self.labels), len(bx)
        gw = [[0.0] * self.dim for _ in range(k)]
        gb = [0.0] * k
        for x, y in zip(bx, by):
            p = self._forward(x)[0]
            for j in range(k):
                d = p[j] - (1.0 if j == y else 0.0)
                gb[j] += d
                row = gw[j]
                for i, xi in enumerate(x):
                    row[i] += d * xi
        lr = self.learning_rate
        for j in range(k):
            for i in range(self.dim):
                w[j][i] -= lr * (gw[j][i] / n + self.l2 * w[j][i])
            b[j] -= lr * gb[j] / n

    def _fit_numpy(self, np, xs, ys, rng, order):
        x_mat = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.intp)
        w = np.asarray(self.params["w"], dtype=np.float64)
        b = np.asarray(self.params["b"], dtype=np.float64)
        lr, l2, bs = self.learning_rate, self.l2, self.batch_size
        total = len(order)
        for _ in range(self.epochs):
            rng.shuffle(order)
            for start in range(0, total, bs):
                batch = order[start:start + bs]
                n = len(batch)
                xb = x_mat[batch]
                yb = y_arr[batch]
                d = _softmax_np(np, xb @ w.T + b)
                d[np.arange(n), yb] -= 1.0
                gw = d.T @ xb
                gb = d.sum(axis=0)
                w -= lr * (gw / n + l2 * w)
                b -= lr * (gb / n)
        self.params = {"w": w.tolist(), "b": b.tolist()}

    def _prepare_weights_numpy(self, np):
        return (
            np.asarray(self.params["w"], dtype=np.float64),
            np.asarray(self.params["b"], dtype=np.float64),
        )

    def _predict_proba_numpy(self, np, xs, weights=None):
        x_mat = np.asarray(xs, dtype=np.float64)
        w, b = weights if weights is not None else self._prepare_weights_numpy(np)
        return _softmax_np(np, x_mat @ w.T + b).tolist()


class MLP(_Model):
    kind = "mlp"

    def _init(self, rng):
        k, h = len(self.labels), self.hidden
        s1, s2 = 1.0 / math.sqrt(self.dim), 1.0 / math.sqrt(h)
        self.params = {
            "w1": [[rng.uniform(-s1, s1) for _ in range(self.dim)] for _ in range(h)],
            "b1": [0.0] * h,
            "w2": [[rng.uniform(-s2, s2) for _ in range(h)] for _ in range(k)],
            "b2": [0.0] * k,
        }

    def _forward(self, x):
        p = self.params
        a = [math.tanh(v) for v in _affine(p["w1"], p["b1"], x)]
        return [a, _softmax(_affine(p["w2"], p["b2"], a))]

    def _step(self, bx, by):
        p = self.params
        k, h, n = len(self.labels), self.hidden, len(bx)
        gw1 = [[0.0] * self.dim for _ in range(h)]
        gb1 = [0.0] * h
        gw2 = [[0.0] * h for _ in range(k)]
        gb2 = [0.0] * k
        for x, y in zip(bx, by):
            a, out = self._forward(x)
            d2 = [out[j] - (1.0 if j == y else 0.0) for j in range(k)]
            for j in range(k):
                gb2[j] += d2[j]
                for u in range(h):
                    gw2[j][u] += d2[j] * a[u]
            for u in range(h):
                d1 = sum(d2[j] * p["w2"][j][u] for j in range(k)) * (1.0 - a[u] * a[u])
                gb1[u] += d1
                row = gw1[u]
                for i, xi in enumerate(x):
                    row[i] += d1 * xi
        lr, l2 = self.learning_rate, self.l2
        for w, g in ((p["w1"], gw1), (p["w2"], gw2)):
            for wr, gr in zip(w, g):
                for i in range(len(wr)):
                    wr[i] -= lr * (gr[i] / n + l2 * wr[i])
        for b, g in ((p["b1"], gb1), (p["b2"], gb2)):
            for i in range(len(b)):
                b[i] -= lr * g[i] / n

    def _fit_numpy(self, np, xs, ys, rng, order):
        x_mat = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.intp)
        w1 = np.asarray(self.params["w1"], dtype=np.float64)
        b1 = np.asarray(self.params["b1"], dtype=np.float64)
        w2 = np.asarray(self.params["w2"], dtype=np.float64)
        b2 = np.asarray(self.params["b2"], dtype=np.float64)
        lr, l2, bs = self.learning_rate, self.l2, self.batch_size
        total = len(order)
        for _ in range(self.epochs):
            rng.shuffle(order)
            for start in range(0, total, bs):
                batch = order[start:start + bs]
                n = len(batch)
                xb = x_mat[batch]
                yb = y_arr[batch]
                a = np.tanh(xb @ w1.T + b1)
                d2 = _softmax_np(np, a @ w2.T + b2)
                d2[np.arange(n), yb] -= 1.0
                gw2 = d2.T @ a
                gb2 = d2.sum(axis=0)
                d1 = (d2 @ w2) * (1.0 - a * a)
                gw1 = d1.T @ xb
                gb1 = d1.sum(axis=0)
                w1 -= lr * (gw1 / n + l2 * w1)
                w2 -= lr * (gw2 / n + l2 * w2)
                b1 -= lr * (gb1 / n)
                b2 -= lr * (gb2 / n)
        self.params = {
            "w1": w1.tolist(),
            "b1": b1.tolist(),
            "w2": w2.tolist(),
            "b2": b2.tolist(),
        }

    def _prepare_weights_numpy(self, np):
        return (
            np.asarray(self.params["w1"], dtype=np.float64),
            np.asarray(self.params["b1"], dtype=np.float64),
            np.asarray(self.params["w2"], dtype=np.float64),
            np.asarray(self.params["b2"], dtype=np.float64),
        )

    def _predict_proba_numpy(self, np, xs, weights=None):
        x_mat = np.asarray(xs, dtype=np.float64)
        w1, b1, w2, b2 = weights if weights is not None else self._prepare_weights_numpy(np)
        a = np.tanh(x_mat @ w1.T + b1)
        return _softmax_np(np, a @ w2.T + b2).tolist()


MODELS = {LogisticRegression.kind: LogisticRegression, MLP.kind: MLP}


def make_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def load_model(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    model = make_model(data["kind"], **data["config"])
    model.labels, model.dim, model.params = data["labels"], data["dim"], data["params"]
    return model


def evaluate(model, rows, vectors):
    """Return macro-F1, per-label precision/recall/F1/support and sample sizes on rows."""
    predicted = model.predict(rows, vectors) if rows else []
    gold = [row[2] for row in rows]
    labels = sorted(set(model.labels) | set(gold))
    per_label = {}
    for label in labels:
        tp = sum(1 for g, p in zip(gold, predicted) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, predicted) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, predicted) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1,
                            "support": tp + fn, "seen_in_train": label in model.labels}
    macro = sum(v["f1"] for v in per_label.values()) / len(per_label) if per_label else 0.0
    return {"macro_f1": macro, "per_label": per_label, "examples": len(rows),
            "documents": len({row[1] for row in rows})}


def load_vectors(path, wanted):
    """Stream a JSONL of {"node_id", "vector"}, keeping only node ids in wanted."""
    if isinstance(wanted, (str, bytes)):
        raise TypeError("wanted must be a collection of node ids, not str/bytes")
    vectors = {}
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}: line {lineno}: malformed record: {exc}") from None
            if not isinstance(record, dict) or not isinstance(record.get("node_id"), str):
                raise ValueError(f"{path}: line {lineno}: expected object with str node_id")
            if record["node_id"] in wanted:
                vectors[record["node_id"]] = record.get("vector")
    return vectors


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m analysis.classifier_head")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--model", choices=sorted(MODELS), default="logreg")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", type=float, default=0.2)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    split = build_training_set(
        CandidateLabelStore(args.labels).iter_candidates(),
        load_document_map(args.documents),
        held_out_fraction=args.held_out,
        seed=args.seed,
    )
    wanted = {row[0] for row in split["train"]} | {row[0] for row in split["held_out"]}
    vectors = load_vectors(args.vectors, wanted)
    model = make_model(args.model, seed=args.seed).fit(split["train"], vectors)
    if args.out:
        model.save(args.out)
    report = {"model": args.model, "seed": args.seed,
              "train": split["counts"]["train"],
              "held_out": evaluate(model, split["held_out"], vectors)}
    json.dump(report, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
