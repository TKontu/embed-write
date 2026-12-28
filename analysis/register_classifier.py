"""RG-03 binary corpus-vs-LLM classifier on sentence embeddings (G-06).

Second register-fit arm alongside ``analysis.register_profile`` (RG-01/RG-05):
trains a deterministic binary classifier (``"corpus"`` vs ``"llm"``) over
sentence embeddings using PT-02's stdlib ``LogisticRegression`` or ``MLP``,
splits whole documents deterministically via ``sha256(f"{seed}:{document_id}")``
without document leakage, evaluates held-out binary metrics (including
``macro_f1`` and exact tie-aware Mann-Whitney U ``roc_auc``), and emits a
G-06-gated ``register_fit`` ``Signal`` (default off per invariant I6; never
combined into an aggregate quality score per invariant I8).

Scale and memory bound:
    ``CorpusVsLLMClassifier.fit`` consumes ``examples`` once and holds
    ``O(examples * dim)`` training vectors in memory (inherited from PT-02's
    ``LogisticRegression`` and ``MLP``). ``predict_one`` and lazy streaming
    ``iter_predict_batch`` run in ``O(dim)`` extra memory per sentence;
    verified at ``100,000``-sentence streaming inference scale in
    ``tests/test_register_classifier.py``.

Connections:
    Consumes ``LogisticRegression`` and ``MLP`` (PT-02), ``Signal`` and
    ``LAYERS`` (SF-01..03), ``SignalFlag`` and ``default_flags`` (SF-04), and
    ``CrossLevelError`` / ``LevelVector`` (invariant I2). Production callers:
    ``analysis/live_register_pilot.py``, ``analysis/live_register_style_pilot.py``,
    and ``analysis/baseline_rewrites.py``. G-06-gated ``register_fit`` signal
    remains default off until gate G-06 passes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from typing import Any

from analysis.classifier_head import LogisticRegression, MLP
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import LAYERS, Signal
from service.vectors import CrossLevelError, LevelVector

__all__ = [
    "CLASSES",
    "CORPUS_LABEL",
    "CrossLevelError",
    "DEFAULT_MIN_SUPPORT",
    "LEVEL",
    "LLM_LABEL",
    "METHOD_REF",
    "BinaryEvalMetrics",
    "CorpusVsLLMClassifier",
    "RegisterClassifierAssessment",
    "RegisterExample",
    "emit_classifier_signal",
    "split_by_document",
]

CORPUS_LABEL = "corpus"
LLM_LABEL = "llm"
CLASSES = (CORPUS_LABEL, LLM_LABEL)
LEVEL = "sentence"
METHOD_REF = "rg-03-corpus-vs-llm-classifier"
DEFAULT_MIN_SUPPORT = 5

_KNOWN_LEVELS = frozenset({"sentence", "block", "section"})
_MODEL_CLASSES: dict[str, type[LogisticRegression] | type[MLP]] = {
    "logreg": LogisticRegression,
    "mlp": MLP,
}
_PROB_SUM_TOL = 1e-6


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_sentence_level(name: str, value: object) -> str:
    if not isinstance(value, str) or value not in _KNOWN_LEVELS:
        raise ValueError(f"{name} must be {LEVEL!r}, got {value!r}")
    if value != LEVEL:
        raise CrossLevelError(
            f"RG-03 corpus-vs-LLM classifier requires {LEVEL!r} embeddings, got {value!r}"
        )
    return value


def _require_source(name: str, value: object) -> str:
    if not isinstance(value, str) or value not in CLASSES:
        raise ValueError(f"{name} must be one of {CLASSES}, got {value!r}")
    return value


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer (not bool)")
    return value


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer (not bool)")
    return value


def _require_non_negative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (not bool)")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _require_unit_interval(name: str, value: object) -> float:
    val = _require_finite_float(name, value)
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")
    return val


def _reject_bare_str_or_bytes(name: str, value: object) -> None:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(
            f"{name} must be an iterable of RegisterExample, not {type(value).__name__}"
        )


def _unwrap_sentence_level_vector(name: str, vector: object) -> object:
    """Enforce I2 sentence-level match for ``LevelVector`` and unwrap its tuple."""
    if isinstance(vector, LevelVector):
        if vector.level.value != LEVEL:
            raise CrossLevelError(
                f"RG-03 corpus-vs-LLM classifier requires {LEVEL!r} LevelVector "
                f"for {name}, got {vector.level.value!r}"
            )
        return vector.values
    return vector


def _validate_vector(name: str, vector: object) -> tuple[float, ...]:
    """Validate a non-empty, finite, non-bool, non-zero numeric sequence."""
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a non-empty numeric sequence")
    if len(vector) == 0:
        raise ValueError(f"{name} must be non-empty")
    raw: list[float] = []
    max_abs = 0.0
    for component in vector:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ValueError(f"{name} components must be finite numbers (not bool)")
        val = float(component)
        if not math.isfinite(val):
            raise ValueError(f"{name} components must be finite")
        raw.append(val)
        abs_val = abs(val)
        if abs_val > max_abs:
            max_abs = abs_val
    if max_abs == 0.0:
        raise ValueError(f"{name} must be non-zero")
    return tuple(raw)


def _validate_float_vector(name: str, values: object, expected_len: int) -> list[float]:
    """Validate a finite non-bool numeric list of exact length (zeros allowed)."""
    if not isinstance(values, list) or len(values) != expected_len:
        raise ValueError(f"{name} must be a list of length {expected_len}")
    out: list[float] = []
    for item in values:
        out.append(_require_finite_float(name, item))
    return out


def _validate_float_matrix(
    name: str, rows: object, expected_rows: int, expected_cols: int
) -> list[list[float]]:
    """Validate a 2D finite non-bool numeric matrix of exact shape."""
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise ValueError(
            f"{name} must be a list of {expected_rows} rows of length {expected_cols}"
        )
    return [
        _validate_float_vector(f"{name}[{idx}]", row, expected_cols)
        for idx, row in enumerate(rows)
    ]


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _exact_roc_auc(probs_llm: Sequence[float], is_llm: Sequence[bool]) -> float | None:
    """Exact tie-aware Mann-Whitney U ROC-AUC on ``p_llm``.

    Returns ``None`` when either class has zero examples.
    """
    n_pos = sum(1 for flag in is_llm if flag)
    n_neg = len(is_llm) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    ordered = sorted(zip(probs_llm, is_llm), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    idx = 0
    total = len(ordered)
    while idx < total:
        end = idx + 1
        prob = ordered[idx][0]
        while end < total and ordered[end][0] == prob:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        pos_in_group = sum(1 for k in range(idx, end) if ordered[k][1])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return _clamp01(u_stat / (n_pos * n_neg))


@dataclass(frozen=True)
class RegisterExample:
    """One sentence-level embedding labelled as ``"corpus"`` or ``"llm"``."""

    node_id: str
    document_id: str
    source: str
    level: str
    vector: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_non_empty_str("document_id", self.document_id)
        _require_source("source", self.source)
        _require_sentence_level("level", self.level)
        unwrapped = _unwrap_sentence_level_vector("vector", self.vector)
        validated = _validate_vector("vector", unwrapped)
        object.__setattr__(self, "vector", validated)


@dataclass(frozen=True)
class BinaryEvalMetrics:
    """Frozen held-out evaluation summary for the corpus-vs-LLM classifier."""

    examples: int
    documents: int
    corpus_count: int
    llm_count: int
    accuracy: float
    precision_llm: float
    recall_llm: float
    f1_llm: float
    macro_f1: float
    roc_auc: float | None

    def __post_init__(self) -> None:
        _require_non_negative_int("examples", self.examples)
        _require_non_negative_int("documents", self.documents)
        _require_non_negative_int("corpus_count", self.corpus_count)
        _require_non_negative_int("llm_count", self.llm_count)
        if self.corpus_count + self.llm_count != self.examples:
            raise ValueError("corpus_count + llm_count must equal examples")
        if self.documents > self.examples:
            raise ValueError("documents cannot exceed examples")
        object.__setattr__(
            self, "accuracy", _require_unit_interval("accuracy", self.accuracy)
        )
        object.__setattr__(
            self,
            "precision_llm",
            _require_unit_interval("precision_llm", self.precision_llm),
        )
        object.__setattr__(
            self,
            "recall_llm",
            _require_unit_interval("recall_llm", self.recall_llm),
        )
        object.__setattr__(
            self, "f1_llm", _require_unit_interval("f1_llm", self.f1_llm)
        )
        object.__setattr__(
            self, "macro_f1", _require_unit_interval("macro_f1", self.macro_f1)
        )
        if self.roc_auc is not None:
            object.__setattr__(
                self, "roc_auc", _require_unit_interval("roc_auc", self.roc_auc)
            )


@dataclass(frozen=True)
class RegisterClassifierAssessment:
    """Frozen per-sentence corpus-vs-LLM prediction and support-scaled confidence."""

    node_id: str
    level: str
    p_corpus: float
    p_llm: float
    predicted_source: str
    confidence: float
    document_support: int
    sufficient_support: bool

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_sentence_level("level", self.level)
        p_c = _require_unit_interval("p_corpus", self.p_corpus)
        p_l = _require_unit_interval("p_llm", self.p_llm)
        if abs((p_c + p_l) - 1.0) > _PROB_SUM_TOL:
            raise ValueError(f"p_corpus + p_llm must sum to 1.0, got {p_c + p_l}")
        object.__setattr__(self, "p_corpus", p_c)
        object.__setattr__(self, "p_llm", p_l)
        _require_source("predicted_source", self.predicted_source)
        object.__setattr__(
            self, "confidence", _require_unit_interval("confidence", self.confidence)
        )
        _require_non_negative_int("document_support", self.document_support)
        if not isinstance(self.sufficient_support, bool):
            raise ValueError("sufficient_support must be a bool")


def _is_held_out(document_id: str, seed: int, fraction: float) -> bool:
    digest = hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def split_by_document(
    examples: Iterable[RegisterExample],
    *,
    held_out_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[tuple[RegisterExample, ...], tuple[RegisterExample, ...]]:
    """Deterministically split examples by whole document via ``sha256(seed:document_id)``.

    No document leaks across train and held-out. Output tuples are sorted by
    ``(document_id, node_id)`` so the split is independent of input order.
    """
    _reject_bare_str_or_bytes("examples", examples)
    frac = _require_finite_float("held_out_fraction", held_out_fraction)
    if not 0.0 < frac < 1.0:
        raise ValueError(
            f"held_out_fraction must be strictly between 0.0 and 1.0, got {frac}"
        )
    _require_int("seed", seed)

    seen_nodes: set[str] = set()
    train: list[RegisterExample] = []
    held_out: list[RegisterExample] = []

    for example in examples:
        if not isinstance(example, RegisterExample):
            raise TypeError(
                f"example must be a RegisterExample, got {type(example).__name__}"
            )
        _require_sentence_level("level", example.level)
        if example.node_id in seen_nodes:
            raise ValueError(f"duplicate node_id {example.node_id!r}")
        seen_nodes.add(example.node_id)
        if _is_held_out(example.document_id, seed, frac):
            held_out.append(example)
        else:
            train.append(example)

    if not seen_nodes:
        raise ValueError("examples must not be empty")

    train.sort(key=lambda ex: (ex.document_id, ex.node_id))
    held_out.sort(key=lambda ex: (ex.document_id, ex.node_id))
    return tuple(train), tuple(held_out)


class CorpusVsLLMClassifier:
    """Deterministic binary corpus-vs-LLM classifier on sentence embeddings."""

    def __init__(
        self,
        model_kind: str = "logreg",
        *,
        seed: int = 0,
        epochs: int = 200,
        learning_rate: float = 0.5,
        l2: float = 1e-4,
        batch_size: int = 32,
        hidden: int = 16,
        min_support: int = DEFAULT_MIN_SUPPORT,
    ) -> None:
        if not isinstance(model_kind, str) or model_kind not in _MODEL_CLASSES:
            raise ValueError(
                f"model_kind must be one of {sorted(_MODEL_CLASSES)}, got {model_kind!r}"
            )
        _require_int("seed", seed)
        _require_positive_int("epochs", epochs)
        lr = _require_finite_float("learning_rate", learning_rate)
        if lr <= 0.0:
            raise ValueError(f"learning_rate must be > 0.0, got {lr}")
        l2_val = _require_finite_float("l2", l2)
        if l2_val < 0.0:
            raise ValueError(f"l2 must be >= 0.0, got {l2_val}")
        _require_positive_int("batch_size", batch_size)
        _require_positive_int("hidden", hidden)
        _require_positive_int("min_support", min_support)

        self.model_kind = model_kind
        self.seed = seed
        self.epochs = epochs
        self.learning_rate = lr
        self.l2 = l2_val
        self.batch_size = batch_size
        self.hidden = hidden
        self.min_support = min_support

        self.dimension: int | None = None
        self.train_examples: int = 0
        self.document_support: int = 0
        self.corpus_documents: int = 0
        self.llm_documents: int = 0
        self._model: LogisticRegression | MLP | None = None

    def _require_fitted(self) -> LogisticRegression | MLP:
        if self._model is None or self.dimension is None:
            raise RuntimeError("CorpusVsLLMClassifier must be fitted before use")
        return self._model

    def fit(self, examples: Iterable[RegisterExample]) -> CorpusVsLLMClassifier:
        """Fit the binary classifier on sentence-level ``RegisterExample`` records.

        Consumes ``examples`` once and holds ``O(examples * dim)`` vectors in
        memory (inherited from PT-02). Raises ``CrossLevelError`` on non-sentence
        levels and ``ValueError`` on empty input, dimension mismatch, duplicate
        ``node_id``, or missing class.
        """
        _reject_bare_str_or_bytes("examples", examples)
        collected: list[RegisterExample] = []
        seen_nodes: set[str] = set()
        dimension: int | None = None
        all_docs: set[str] = set()
        corpus_docs: set[str] = set()
        llm_docs: set[str] = set()
        seen_classes: set[str] = set()

        for example in examples:
            if not isinstance(example, RegisterExample):
                raise TypeError(
                    f"example must be a RegisterExample, got {type(example).__name__}"
                )
            _require_sentence_level("level", example.level)
            _require_source("source", example.source)
            vec = _validate_vector("vector", example.vector)
            if example.node_id in seen_nodes:
                raise ValueError(f"duplicate node_id {example.node_id!r}")
            seen_nodes.add(example.node_id)

            if dimension is None:
                dimension = len(vec)
            elif len(vec) != dimension:
                raise ValueError(
                    f"vector dimension mismatch: expected {dimension}, got {len(vec)}"
                )

            all_docs.add(example.document_id)
            if example.source == CORPUS_LABEL:
                corpus_docs.add(example.document_id)
            else:
                llm_docs.add(example.document_id)
            seen_classes.add(example.source)
            collected.append(example)

        if not collected or dimension is None:
            raise ValueError("examples must not be empty")
        if seen_classes != set(CLASSES):
            missing = sorted(set(CLASSES) - seen_classes)
            raise ValueError(
                f"training set must contain both classes {CLASSES}; missing {missing}"
            )

        collected.sort(key=lambda ex: (ex.document_id, ex.node_id))
        rows = [
            (ex.node_id, ex.document_id, ex.source, "register") for ex in collected
        ]
        vectors = {ex.node_id: ex.vector for ex in collected}

        model_cls = _MODEL_CLASSES[self.model_kind]
        model = model_cls(
            seed=self.seed,
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            l2=self.l2,
            batch_size=self.batch_size,
            hidden=self.hidden,
        )
        model.fit(rows, vectors)

        self.dimension = dimension
        self.train_examples = len(collected)
        self.document_support = len(all_docs)
        self.corpus_documents = len(corpus_docs)
        self.llm_documents = len(llm_docs)
        self._model = model
        return self

    def predict_one(
        self,
        *,
        node_id: str,
        level: str,
        vector: Sequence[float] | LevelVector,
    ) -> RegisterClassifierAssessment:
        """Predict corpus-vs-LLM probability for one sentence in ``O(dim)``."""
        model = self._require_fitted()
        _require_non_empty_str("node_id", node_id)
        _require_sentence_level("level", level)
        unwrapped = _unwrap_sentence_level_vector("vector", vector)
        raw_vec = _validate_vector("vector", unwrapped)
        if len(raw_vec) != self.dimension:
            raise ValueError(
                f"vector dimension mismatch: expected {self.dimension}, got {len(raw_vec)}"
            )

        probs = model._forward(raw_vec)[-1]
        corpus_idx = model.labels.index(CORPUS_LABEL)
        llm_idx = model.labels.index(LLM_LABEL)
        raw_c = float(probs[corpus_idx])
        raw_l = float(probs[llm_idx])
        total = raw_c + raw_l
        if not math.isfinite(total) or total <= 0.0:
            raise RuntimeError("model produced non-finite or zero probability sum")
        p_llm = _clamp01(raw_l / total)
        p_corpus = _clamp01(1.0 - p_llm)

        predicted_source = LLM_LABEL if p_llm >= 0.5 else CORPUS_LABEL
        support_factor = min(1.0, self.document_support / self.min_support)
        confidence = _clamp01(support_factor * max(p_corpus, p_llm))
        sufficient_support = self.document_support >= self.min_support

        return RegisterClassifierAssessment(
            node_id=node_id,
            level=level,
            p_corpus=p_corpus,
            p_llm=p_llm,
            predicted_source=predicted_source,
            confidence=confidence,
            document_support=self.document_support,
            sufficient_support=sufficient_support,
        )

    def iter_predict_batch(
        self, examples: Iterable[RegisterExample]
    ) -> Iterator[RegisterClassifierAssessment]:
        """Lazily stream predictions for ``RegisterExample`` records in ``O(dim)`` memory."""
        self._require_fitted()
        _reject_bare_str_or_bytes("examples", examples)

        def _stream() -> Iterator[RegisterClassifierAssessment]:
            for example in examples:
                if not isinstance(example, RegisterExample):
                    raise TypeError(
                        f"example must be a RegisterExample, got {type(example).__name__}"
                    )
                yield self.predict_one(
                    node_id=example.node_id,
                    level=example.level,
                    vector=example.vector,
                )

        return _stream()

    def predict_batch(
        self, examples: Iterable[RegisterExample]
    ) -> list[RegisterClassifierAssessment]:
        """Stream predictions for an iterable of ``RegisterExample`` in stream order."""
        return list(self.iter_predict_batch(examples))

    def evaluate(self, examples: Iterable[RegisterExample]) -> BinaryEvalMetrics:
        """Compute deterministic held-out binary evaluation metrics."""
        self._require_fitted()
        _reject_bare_str_or_bytes("examples", examples)
        docs: set[str] = set()
        probs_llm: list[float] = []
        is_llm: list[bool] = []
        gold_sources: list[str] = []
        pred_sources: list[str] = []

        for example in examples:
            if not isinstance(example, RegisterExample):
                raise TypeError(
                    f"example must be a RegisterExample, got {type(example).__name__}"
                )
            assessment = self.predict_one(
                node_id=example.node_id,
                level=example.level,
                vector=example.vector,
            )
            docs.add(example.document_id)
            probs_llm.append(assessment.p_llm)
            is_llm.append(example.source == LLM_LABEL)
            gold_sources.append(example.source)
            pred_sources.append(assessment.predicted_source)

        total = len(gold_sources)
        if total == 0:
            raise ValueError("examples must not be empty")

        llm_count = sum(1 for flag in is_llm if flag)
        corpus_count = total - llm_count
        correct = sum(1 for g, p in zip(gold_sources, pred_sources) if g == p)
        accuracy = correct / total

        def _class_prf(target: str) -> tuple[float, float, float]:
            tp = sum(
                1 for g, p in zip(gold_sources, pred_sources) if g == target and p == target
            )
            fp = sum(
                1 for g, p in zip(gold_sources, pred_sources) if g != target and p == target
            )
            fn = sum(
                1 for g, p in zip(gold_sources, pred_sources) if g == target and p != target
            )
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            return prec, rec, f1

        precision_llm, recall_llm, f1_llm = _class_prf(LLM_LABEL)
        _, _, f1_corpus = _class_prf(CORPUS_LABEL)
        macro_f1 = 0.5 * (f1_corpus + f1_llm)
        roc_auc = _exact_roc_auc(probs_llm, is_llm)

        return BinaryEvalMetrics(
            examples=total,
            documents=len(docs),
            corpus_count=corpus_count,
            llm_count=llm_count,
            accuracy=accuracy,
            precision_llm=precision_llm,
            recall_llm=recall_llm,
            f1_llm=f1_llm,
            macro_f1=macro_f1,
            roc_auc=roc_auc,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the fitted classifier to a JSON-compatible dictionary."""
        model = self._require_fitted()
        raw_model = model.to_dict()
        raw_params = raw_model["params"]
        if self.model_kind == "logreg":
            params_copy: dict[str, Any] = {
                "w": [[float(x) for x in row] for row in raw_params["w"]],
                "b": [float(x) for x in raw_params["b"]],
            }
        else:
            params_copy = {
                "w1": [[float(x) for x in row] for row in raw_params["w1"]],
                "b1": [float(x) for x in raw_params["b1"]],
                "w2": [[float(x) for x in row] for row in raw_params["w2"]],
                "b2": [float(x) for x in raw_params["b2"]],
            }
        config = {
            "seed": self.seed,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "batch_size": self.batch_size,
            "hidden": self.hidden,
        }
        return {
            "version": 1,
            "model_kind": self.model_kind,
            "level": LEVEL,
            "classes": list(CLASSES),
            "dimension": self.dimension,
            "train_examples": self.train_examples,
            "document_support": self.document_support,
            "corpus_documents": self.corpus_documents,
            "llm_documents": self.llm_documents,
            "min_support": self.min_support,
            "config": dict(config),
            "model": {
                "kind": raw_model["kind"],
                "labels": list(raw_model["labels"]),
                "dim": raw_model["dim"],
                "params": params_copy,
                "config": dict(config),
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CorpusVsLLMClassifier:
        """Deserialize and strictly validate a ``CorpusVsLLMClassifier``."""
        if not isinstance(data, Mapping):
            raise ValueError("classifier data must be a mapping")
        expected_keys = {
            "version",
            "model_kind",
            "level",
            "classes",
            "dimension",
            "train_examples",
            "document_support",
            "corpus_documents",
            "llm_documents",
            "min_support",
            "config",
            "model",
        }
        keys = set(data.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"classifier keys mismatch: missing={missing}, extra={extra}"
            )

        version = _require_int("version", data["version"])
        if version != 1:
            raise ValueError(f"unsupported classifier version {version!r}")

        if data["level"] != LEVEL:
            raise ValueError(f"level must be {LEVEL!r}, got {data['level']!r}")

        classes = data["classes"]
        if not isinstance(classes, list) or tuple(classes) != CLASSES:
            raise ValueError(f"classes must be {list(CLASSES)!r}, got {classes!r}")

        model_kind = data["model_kind"]
        dimension = _require_positive_int("dimension", data["dimension"])
        train_examples = _require_positive_int("train_examples", data["train_examples"])
        document_support = _require_positive_int(
            "document_support", data["document_support"]
        )
        corpus_documents = _require_positive_int(
            "corpus_documents", data["corpus_documents"]
        )
        llm_documents = _require_positive_int("llm_documents", data["llm_documents"])
        min_support = _require_positive_int("min_support", data["min_support"])

        if document_support > train_examples:
            raise ValueError("document_support cannot exceed train_examples")
        if corpus_documents > document_support or llm_documents > document_support:
            raise ValueError("class document counts cannot exceed document_support")

        config = data["config"]
        expected_cfg_keys = {
            "seed",
            "epochs",
            "learning_rate",
            "l2",
            "batch_size",
            "hidden",
        }
        if not isinstance(config, Mapping) or set(config.keys()) != expected_cfg_keys:
            raise ValueError("config must be a mapping with exact hyperparameter keys")

        instance = cls(
            model_kind=model_kind,
            seed=config["seed"],
            epochs=config["epochs"],
            learning_rate=config["learning_rate"],
            l2=config["l2"],
            batch_size=config["batch_size"],
            hidden=config["hidden"],
            min_support=min_support,
        )

        model_data = data["model"]
        expected_model_keys = {"kind", "labels", "dim", "params", "config"}
        if not isinstance(model_data, Mapping) or set(model_data.keys()) != expected_model_keys:
            raise ValueError("model must be a mapping with exact model keys")
        if model_data["kind"] != model_kind:
            raise ValueError(
                f"model.kind {model_data['kind']!r} does not match model_kind {model_kind!r}"
            )
        if not isinstance(model_data["labels"], list) or tuple(model_data["labels"]) != CLASSES:
            raise ValueError(f"model.labels must be {list(CLASSES)!r}")
        model_dim = _require_positive_int("model.dim", model_data["dim"])
        if model_dim != dimension:
            raise ValueError(
                f"model.dim {model_dim} does not match dimension {dimension}"
            )
        if not isinstance(model_data["config"], Mapping) or dict(model_data["config"]) != {
            "seed": instance.seed,
            "epochs": instance.epochs,
            "learning_rate": instance.learning_rate,
            "l2": instance.l2,
            "batch_size": instance.batch_size,
            "hidden": instance.hidden,
        }:
            raise ValueError("model.config must match top-level config")

        raw_params = model_data["params"]
        if not isinstance(raw_params, Mapping):
            raise ValueError("model.params must be a mapping")

        if model_kind == "logreg":
            if set(raw_params.keys()) != {"w", "b"}:
                raise ValueError("logreg params must have exact keys {'w', 'b'}")
            validated_params: dict[str, Any] = {
                "w": _validate_float_matrix("params.w", raw_params["w"], 2, dimension),
                "b": _validate_float_vector("params.b", raw_params["b"], 2),
            }
        else:
            if set(raw_params.keys()) != {"w1", "b1", "w2", "b2"}:
                raise ValueError(
                    "mlp params must have exact keys {'w1', 'b1', 'w2', 'b2'}"
                )
            validated_params = {
                "w1": _validate_float_matrix(
                    "params.w1", raw_params["w1"], instance.hidden, dimension
                ),
                "b1": _validate_float_vector("params.b1", raw_params["b1"], instance.hidden),
                "w2": _validate_float_matrix(
                    "params.w2", raw_params["w2"], 2, instance.hidden
                ),
                "b2": _validate_float_vector("params.b2", raw_params["b2"], 2),
            }

        model_cls = _MODEL_CLASSES[model_kind]
        model = model_cls(
            seed=instance.seed,
            epochs=instance.epochs,
            learning_rate=instance.learning_rate,
            l2=instance.l2,
            batch_size=instance.batch_size,
            hidden=instance.hidden,
        )
        model.labels = list(CLASSES)
        model.dim = dimension
        model.params = validated_params

        instance.dimension = dimension
        instance.train_examples = train_examples
        instance.document_support = document_support
        instance.corpus_documents = corpus_documents
        instance.llm_documents = llm_documents
        instance._model = model
        return instance


def emit_classifier_signal(
    assessment: RegisterClassifierAssessment,
    *,
    computed_at: str,
    flags: Mapping[str, SignalFlag] | None = None,
    layer: str = "provisional",
    method_ref: str = METHOD_REF,
    require_sufficient_support: bool = True,
) -> Signal | None:
    """Emit a G-06-gated ``register_fit`` ``Signal`` or ``None`` when suppressed.

    Defaults ``flags`` to ``default_flags()`` (where ``register_fit`` is
    ``enabled=False`` until gate G-06 passes, invariant I6).
    """
    if not isinstance(assessment, RegisterClassifierAssessment):
        raise TypeError(
            "assessment must be a RegisterClassifierAssessment, "
            f"got {type(assessment).__name__}"
        )
    _require_non_empty_str("computed_at", computed_at)
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}, got {layer!r}")
    _require_non_empty_str("method_ref", method_ref)
    if not isinstance(require_sufficient_support, bool):
        raise ValueError("require_sufficient_support must be a bool")

    active_flags = default_flags() if flags is None else flags
    flag = active_flags.get("register_fit")
    if flag is None or not flag.enabled:
        return None
    if require_sufficient_support and not assessment.sufficient_support:
        return None

    return Signal(
        node_id=assessment.node_id,
        level=assessment.level,
        kind="register_fit",
        value={
            "arm": "corpus_vs_llm",
            "p_corpus": assessment.p_corpus,
            "p_llm": assessment.p_llm,
            "predicted_source": assessment.predicted_source,
            "document_support": assessment.document_support,
            "sufficient_support": assessment.sufficient_support,
        },
        confidence=assessment.confidence,
        method_ref=method_ref,
        layer=layer,
        computed_at=computed_at,
    )
