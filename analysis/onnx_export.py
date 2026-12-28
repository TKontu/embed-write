"""PT-05 ONNX export, offline CPU inference, and latency benchmark for PT-02/PT-04 heads.

Exports fitted `analysis.classifier_head` models (`LogisticRegression` and `MLP`) with optional
`analysis.calibration` calibrators (`TemperatureScaling` baked into the ONNX graph via `Div`,
`IsotonicCalibration` stored in ONNX `metadata_props` and applied after inference) using a
pure-stdlib protobuf wire serializer (IR version 8, default opset 17, `ai.onnx` domain).

Invariants upheld:
- I2 (same-level embeddings only): `OnnxClassifier` accepts only sentence-level inputs; passing
  `level != "sentence"` or any `service.vectors.LevelVector` whose level is not `Level.SENTENCE`
  raises `service.vectors.CrossLevelError`.
- I8 (no aggregate quality/coherence score): emits only per-move class probabilities and labels.
- I9 (local models only, offline): `onnxruntime.InferenceSession` runs strictly on
  `CPUExecutionProvider` with no network calls; `numpy` and `onnxruntime` are imported lazily on
  first use so importing this module loads no heavy ML/runtime dependencies.

Connections / scale:
- Unwired in live editor/fast-path orchestration by design until a real corpus classifier head is
  trained and gate G-04 passes; consumes PT-02 (`analysis.classifier_head`), PT-04
  (`analysis.calibration`), and `service.vectors` (`Level`, `LevelVector`, `CrossLevelError`).
- `OnnxClassifier.predict_one` uses O(dim * hidden + hidden * labels) constant memory per sentence.
- `OnnxClassifier.iter_predict_proba` streams arbitrary iterables in bounded `O(batch_size * dim)`
  float32 chunks (verified to 100,000 sentences); `predict_proba` chunks automatically above
  `_DEFAULT_BATCH_SIZE` (1024) or when `batch_size` is provided, while returning a materialized
  list of per-sentence probability rows.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

from analysis.calibration import IsotonicCalibration, TemperatureScaling, load_calibrator
from analysis.classifier_head import LogisticRegression, MLP, load_model
from service.vectors import CrossLevelError, Level, LevelVector

if TYPE_CHECKING:
    import numpy as np
    import onnxruntime as ort

_ONNX_IR_VERSION = 8
_ONNX_FLOAT = 1
_ATTR_INT = 2
_PRODUCER_NAME = "embed-write.analysis.onnx_export"
_PLAIN_NUMERIC_TYPES = frozenset((float, int))
_DEFAULT_BATCH_SIZE = 1024


def _import_numpy():
    import numpy as np

    return np


def _import_onnxruntime():
    import onnxruntime as ort

    return ort


# ---------------------------------------------------------------------------
# Minimal pure-stdlib protobuf wire encoder for ONNX ModelProto
# ---------------------------------------------------------------------------

def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_tag(field_number: int, wire_type: int) -> bytes:
    return _encode_varint((field_number << 3) | wire_type)


def _field_varint(field_number: int, value: int) -> bytes:
    return _encode_tag(field_number, 0) + _encode_varint(value)


def _field_bytes(field_number: int, payload: bytes) -> bytes:
    return _encode_tag(field_number, 2) + _encode_varint(len(payload)) + payload


def _field_string(field_number: int, text: str) -> bytes:
    return _field_bytes(field_number, text.encode("utf-8"))


def _tensor_proto(name: str, array: np.ndarray) -> bytes:
    np = _import_numpy()
    arr = np.ascontiguousarray(array, dtype="<f4")
    parts = [_field_varint(1, int(dim)) for dim in arr.shape]
    parts.append(_field_varint(2, _ONNX_FLOAT))
    parts.append(_field_string(8, name))
    parts.append(_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def _attr_int(name: str, value: int) -> bytes:
    return (
        _field_string(1, name)
        + _field_varint(3, value)
        + _field_varint(20, _ATTR_INT)
    )


def _node_proto(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attributes: Sequence[bytes] = (),
) -> bytes:
    parts = [_field_string(1, inp) for inp in inputs]
    parts.extend(_field_string(2, out) for out in outputs)
    parts.append(_field_string(3, name))
    parts.append(_field_string(4, op_type))
    parts.extend(_field_bytes(5, attr) for attr in attributes)
    return b"".join(parts)


def _value_info_proto(name: str, dims: Sequence[int | str], elem_type: int = _ONNX_FLOAT) -> bytes:
    dim_msgs = []
    for dim in dims:
        if isinstance(dim, int):
            dim_msgs.append(_field_bytes(1, _field_varint(1, dim)))
        else:
            dim_msgs.append(_field_bytes(1, _field_string(2, dim)))
    shape_proto = b"".join(dim_msgs)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape_proto)
    type_proto = _field_bytes(1, tensor_type)
    return _field_string(1, name) + _field_bytes(2, type_proto)


def _graph_proto(
    name: str,
    nodes: Sequence[bytes],
    initializers: Sequence[bytes],
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
) -> bytes:
    parts = [_field_bytes(1, node) for node in nodes]
    parts.append(_field_string(2, name))
    parts.extend(_field_bytes(5, init) for init in initializers)
    parts.extend(_field_bytes(11, inp) for inp in inputs)
    parts.extend(_field_bytes(12, out) for out in outputs)
    return b"".join(parts)


def _opset_import_proto(domain: str, version: int) -> bytes:
    parts = []
    if domain:
        parts.append(_field_string(1, domain))
    parts.append(_field_varint(2, version))
    return b"".join(parts)


def _metadata_entry_proto(key: str, value: str) -> bytes:
    return _field_string(1, key) + _field_string(2, value)


def _model_proto(
    graph: bytes,
    opset_version: int,
    metadata_props: dict[str, str],
) -> bytes:
    parts = [
        _field_varint(1, _ONNX_IR_VERSION),
        _field_string(2, _PRODUCER_NAME),
        _field_bytes(7, graph),
        _field_bytes(8, _opset_import_proto("", opset_version)),
    ]
    for key in sorted(metadata_props):
        parts.append(_field_bytes(14, _metadata_entry_proto(key, metadata_props[key])))
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _is_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    np = sys.modules.get("numpy")
    return np is not None and isinstance(value, np.bool_)


def _validate_batch_size(batch_size: Any) -> int:
    if _is_bool(batch_size) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    return batch_size


def _validate_2d_weights(raw: Any, rows: int, cols: int, name: str) -> np.ndarray:
    np = _import_numpy()
    f32_max = float(np.finfo(np.float32).max)
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != rows:
        raise ValueError(f"parameter {name!r} must have {rows} rows")
    matrix = []
    for r_idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != cols:
            raise ValueError(f"parameter {name!r} row {r_idx} must have {cols} columns")
        clean_row = []
        for val in row:
            if _is_bool(val):
                raise ValueError(f"parameter {name!r} contains boolean value")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"parameter {name!r} contains non-numeric value") from exc
            if not math.isfinite(fval) or abs(fval) > f32_max:
                raise ValueError(f"parameter {name!r} contains non-finite value")
            clean_row.append(fval)
        matrix.append(clean_row)
    return np.asarray(matrix, dtype=np.float32)


def _validate_1d_weights(raw: Any, size: int, name: str) -> np.ndarray:
    np = _import_numpy()
    f32_max = float(np.finfo(np.float32).max)
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != size:
        raise ValueError(f"parameter {name!r} must have length {size}")
    clean = []
    for val in raw:
        if _is_bool(val):
            raise ValueError(f"parameter {name!r} contains boolean value")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"parameter {name!r} contains non-numeric value") from exc
        if not math.isfinite(fval) or abs(fval) > f32_max:
            raise ValueError(f"parameter {name!r} contains non-finite value")
        clean.append(fval)
    return np.asarray(clean, dtype=np.float32)


def _validate_calibrator(calibrator: Any) -> tuple[str | None, float | None, dict[str, Any] | None]:
    if calibrator is None:
        return None, None, None
    if isinstance(calibrator, TemperatureScaling):
        temp = calibrator.temperature
        if _is_bool(temp):
            raise ValueError("temperature must be a positive finite float, not bool")
        try:
            t_val = float(temp)
        except (TypeError, ValueError) as exc:
            raise ValueError("temperature must be a positive finite float") from exc
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temp!r}")
        return "temperature", t_val, {"method": "temperature", "temperature": t_val}
    if isinstance(calibrator, IsotonicCalibration):
        xs = getattr(calibrator, "xs", None)
        ys = getattr(calibrator, "ys", None)
        if not isinstance(xs, (list, tuple)) or not isinstance(ys, (list, tuple)):
            raise ValueError("isotonic calibrator must have list xs and ys")
        if not xs or len(xs) != len(ys):
            raise ValueError("isotonic calibrator must be fitted with non-empty matching xs and ys")
        clean_xs = _validate_1d_weights(xs, len(xs), "isotonic.xs").tolist()
        clean_ys = _validate_1d_weights(ys, len(ys), "isotonic.ys").tolist()
        return "isotonic", None, {"method": "isotonic", "xs": clean_xs, "ys": clean_ys}
    raise ValueError(
        f"unsupported calibrator type {type(calibrator).__name__!r}; "
        "expected TemperatureScaling, IsotonicCalibration, or None"
    )


def _check_sentence_level(level: Any) -> None:
    if level == "sentence" or level is Level.SENTENCE:
        return
    raise CrossLevelError(
        f"OnnxClassifier only accepts sentence-level embeddings (I2); got level={level!r}"
    )


def _validate_vector(vector: Any, dim: int) -> np.ndarray:
    np = _import_numpy()
    f32_max = float(np.finfo(np.float32).max)

    if isinstance(vector, LevelVector):
        if vector.level is not Level.SENTENCE:
            raise CrossLevelError(
                f"OnnxClassifier only accepts Level.SENTENCE vectors (I2); got {vector.level.name}"
            )
        arr64 = np.asarray(vector.values, dtype=np.float64)
        if arr64.shape != (dim,):
            raise ValueError(f"expected vector of dimension {dim}, got {arr64.shape[0]}")
        if not bool(np.all(np.isfinite(arr64))) or bool(np.any(np.abs(arr64) > f32_max)):
            raise ValueError("vector must contain only finite floats")
        return arr64.astype(np.float32)

    if isinstance(vector, np.ndarray):
        if vector.ndim != 1:
            raise ValueError(f"expected 1D vector, got shape {vector.shape}")
        if vector.dtype == np.bool_:
            raise ValueError("vector must not contain boolean values")
        if vector.shape[0] != dim:
            raise ValueError(f"expected vector of dimension {dim}, got {vector.shape[0]}")
        if not (
            np.issubdtype(vector.dtype, np.floating)
            or np.issubdtype(vector.dtype, np.integer)
        ):
            raise ValueError(f"vector must be numeric, got dtype {vector.dtype}")
        if vector.dtype == np.float32:
            if not bool(np.all(np.isfinite(vector))):
                raise ValueError("vector must contain only finite floats")
            return vector
        if np.issubdtype(vector.dtype, np.floating):
            if not bool(np.all(np.isfinite(vector))) or bool(np.any(np.abs(vector) > f32_max)):
                raise ValueError("vector must contain only finite floats")
        return np.asarray(vector, dtype=np.float32)

    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise ValueError(f"expected sequence or LevelVector, got {type(vector).__name__}")
    if len(vector) != dim:
        raise ValueError(f"expected vector of dimension {dim}, got {len(vector)}")
    if any(_is_bool(v) for v in vector):
        raise ValueError("vector must not contain boolean values")
    try:
        arr64 = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("vector must contain numeric values") from exc
    if (
        arr64.shape != (dim,)
        or not bool(np.all(np.isfinite(arr64)))
        or bool(np.any(np.abs(arr64) > f32_max))
    ):
        raise ValueError("vector must contain only finite floats")
    return arr64.astype(np.float32)


def validate_sentence_batch(
    vectors: Iterable[Any],
    dim: int,
    *,
    level: Any = "sentence",
) -> np.ndarray:
    """Validate and convert a sentence-level embedding batch to contiguous float32 (n, dim) (I2).

    Fast-paths 2D numeric ``np.ndarray`` inputs and plain ``list[list[float|int]]`` batches
    without Python per-element loops, while preserving exact ``CrossLevelError`` (I2) and
    ``ValueError`` (bool, non-numeric, NaN/Inf, float32 overflow, wrong dim/rank) semantics.
    """
    _check_sentence_level(level)
    if _is_bool(dim) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"dim must be a positive int, got {dim!r}")

    np = _import_numpy()
    f32_max = float(np.finfo(np.float32).max)

    if isinstance(vectors, np.ndarray):
        if vectors.ndim != 2:
            raise ValueError(f"expected 2D vector batch, got shape {vectors.shape}")
        if vectors.dtype == np.bool_:
            raise ValueError("vector batch must not contain boolean values")
        if not (
            np.issubdtype(vectors.dtype, np.floating)
            or np.issubdtype(vectors.dtype, np.integer)
        ):
            raise ValueError(f"vector batch must be numeric, got dtype {vectors.dtype}")
        if vectors.shape[1] != dim:
            raise ValueError(f"expected vectors of dimension {dim}, got {vectors.shape[1]}")
        if vectors.shape[0] == 0:
            return np.empty((0, dim), dtype=np.float32)
        if vectors.dtype == np.float32:
            if not bool(np.all(np.isfinite(vectors))):
                raise ValueError("vector batch must contain only finite floats")
            return np.ascontiguousarray(vectors, dtype=np.float32)
        if np.issubdtype(vectors.dtype, np.floating):
            if not bool(np.all(np.isfinite(vectors))) or bool(np.any(np.abs(vectors) > f32_max)):
                raise ValueError("vector batch must contain only finite floats")
        return np.ascontiguousarray(vectors, dtype=np.float32)

    if isinstance(vectors, (str, bytes)):
        raise ValueError(f"expected iterable of sentence vectors, got {type(vectors).__name__}")

    items = vectors if isinstance(vectors, (list, tuple)) else list(vectors)
    if not items:
        return np.empty((0, dim), dtype=np.float32)

    if all(
        type(row) is list
        and len(row) == dim
        and set(map(type, row)) <= _PLAIN_NUMERIC_TYPES
        for row in items
    ):
        try:
            arr64 = np.asarray(items, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("vector batch must contain finite numeric values") from exc
        if (
            arr64.shape != (len(items), dim)
            or not bool(np.all(np.isfinite(arr64)))
            or bool(np.any(np.abs(arr64) > f32_max))
        ):
            raise ValueError("vector batch must contain only finite floats")
        return np.ascontiguousarray(arr64, dtype=np.float32)

    rows = [_validate_vector(vec, dim) for vec in items]
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Public API: export_onnx, OnnxExportMetadata, OnnxClassifier, benchmark
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OnnxExportMetadata:
    kind: str
    labels: tuple[str, ...]
    dim: int
    opset_version: int
    calibrator_method: str | None
    out_path: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "labels": list(self.labels),
            "dim": self.dim,
            "opset_version": self.opset_version,
            "calibrator_method": self.calibrator_method,
            "out_path": self.out_path,
            "size_bytes": self.size_bytes,
        }


def export_onnx(
    model: LogisticRegression | MLP,
    out_path: str | os.PathLike[str],
    *,
    calibrator: TemperatureScaling | IsotonicCalibration | None = None,
    opset_version: int = 17,
) -> OnnxExportMetadata:
    """Export a fitted PT-02 model (and optional PT-04 calibrator) to standard ONNX."""
    if not isinstance(model, (LogisticRegression, MLP)):
        raise ValueError(
            f"unsupported model type {type(model).__name__!r}; expected LogisticRegression or MLP"
        )
    if _is_bool(opset_version) or not isinstance(opset_version, int) or opset_version < 13:
        raise ValueError(f"opset_version must be an integer >= 13, got {opset_version!r}")

    labels = getattr(model, "labels", None)
    dim = getattr(model, "dim", None)
    params = getattr(model, "params", None)
    if (
        not isinstance(labels, (list, tuple))
        or not labels
        or not all(isinstance(label, str) and label for label in labels)
    ):
        raise ValueError("cannot export unfitted model: labels must be a non-empty list of strings")
    if _is_bool(dim) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"cannot export unfitted model: invalid dim {dim!r}")
    if not isinstance(params, dict):
        raise ValueError("cannot export unfitted model: params missing")

    cal_method, temperature, cal_dict = _validate_calibrator(calibrator)

    np = _import_numpy()
    num_labels = len(labels)
    initializers: list[bytes] = []
    nodes: list[bytes] = []

    if isinstance(model, LogisticRegression):
        if "w" not in params or "b" not in params:
            raise ValueError("LogisticRegression params must contain 'w' and 'b'")
        w = _validate_2d_weights(params["w"], num_labels, dim, "w")
        b = _validate_1d_weights(params["b"], num_labels, "b")
        initializers.append(_tensor_proto("W", w))
        initializers.append(_tensor_proto("b", b))
        nodes.append(
            _node_proto(
                "Gemm",
                inputs=["x", "W", "b"],
                outputs=["logits"],
                name="logreg_gemm",
                attributes=[_attr_int("transB", 1)],
            )
        )
    else:
        for key in ("w1", "b1", "w2", "b2"):
            if key not in params:
                raise ValueError(f"MLP params must contain {key!r}")
        raw_b1 = params["b1"]
        if not isinstance(raw_b1, (list, tuple, np.ndarray)) or len(raw_b1) == 0:
            raise ValueError("MLP parameter 'b1' must be a non-empty sequence")
        hidden = len(raw_b1)
        w1 = _validate_2d_weights(params["w1"], hidden, dim, "w1")
        b1 = _validate_1d_weights(raw_b1, hidden, "b1")
        w2 = _validate_2d_weights(params["w2"], num_labels, hidden, "w2")
        b2 = _validate_1d_weights(params["b2"], num_labels, "b2")
        initializers.extend([
            _tensor_proto("W1", w1),
            _tensor_proto("b1", b1),
            _tensor_proto("W2", w2),
            _tensor_proto("b2", b2),
        ])
        nodes.extend([
            _node_proto(
                "Gemm",
                inputs=["x", "W1", "b1"],
                outputs=["h_pre"],
                name="mlp_gemm1",
                attributes=[_attr_int("transB", 1)],
            ),
            _node_proto(
                "Tanh",
                inputs=["h_pre"],
                outputs=["h"],
                name="mlp_tanh",
            ),
            _node_proto(
                "Gemm",
                inputs=["h", "W2", "b2"],
                outputs=["logits"],
                name="mlp_gemm2",
                attributes=[_attr_int("transB", 1)],
            ),
        ])

    softmax_input = "logits"
    if cal_method == "temperature" and temperature is not None:
        t_tensor = np.asarray([temperature], dtype=np.float32)
        initializers.append(_tensor_proto("temperature", t_tensor))
        nodes.append(
            _node_proto(
                "Div",
                inputs=["logits", "temperature"],
                outputs=["scaled_logits"],
                name="temperature_div",
            )
        )
        softmax_input = "scaled_logits"

    nodes.append(
        _node_proto(
            "Softmax",
            inputs=[softmax_input],
            outputs=["probabilities"],
            name="output_softmax",
            attributes=[_attr_int("axis", 1)],
        )
    )

    graph_inputs = [_value_info_proto("x", ["batch", dim])]
    graph_outputs = [_value_info_proto("probabilities", ["batch", num_labels])]
    graph = _graph_proto(
        name=f"move_classifier_{model.kind}",
        nodes=nodes,
        initializers=initializers,
        inputs=graph_inputs,
        outputs=graph_outputs,
    )

    metadata_props: dict[str, str] = {
        "dim": str(dim),
        "kind": model.kind,
        "labels": json.dumps(list(labels)),
        "opset_version": str(opset_version),
    }
    if cal_dict is not None:
        metadata_props["calibrator"] = json.dumps(cal_dict, sort_keys=True)

    payload = _model_proto(graph=graph, opset_version=opset_version, metadata_props=metadata_props)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=".onnx_export_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return OnnxExportMetadata(
        kind=model.kind,
        labels=tuple(labels),
        dim=dim,
        opset_version=opset_version,
        calibrator_method=cal_method,
        out_path=str(dest),
        size_bytes=len(payload),
    )


class OnnxClassifier:
    """Offline CPU ONNX Runtime wrapper for exported PT-02/PT-04 move classifiers."""

    def __init__(
        self,
        session: ort.InferenceSession,
        *,
        kind: str,
        labels: Sequence[str],
        dim: int,
        calibrator_method: str | None = None,
        isotonic: IsotonicCalibration | None = None,
        opset_version: int | None = None,
    ) -> None:
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._output_name = session.get_outputs()[0].name
        self.kind = kind
        self.labels = tuple(labels)
        self.dim = dim
        self.calibrator_method = calibrator_method
        self._isotonic = isotonic
        self.opset_version = opset_version

    @classmethod
    def load(
        cls,
        onnx_path: str | os.PathLike[str],
        *,
        intra_op_num_threads: int = 1,
    ) -> OnnxClassifier:
        if _is_bool(intra_op_num_threads) or not isinstance(intra_op_num_threads, int) or intra_op_num_threads < 1:
            raise ValueError(
                f"intra_op_num_threads must be a positive int, got {intra_op_num_threads!r}"
            )
        ort = _import_onnxruntime()
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_op_num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        meta = session.get_modelmeta().custom_metadata_map
        for required_key in ("kind", "labels", "dim"):
            if required_key not in meta:
                raise ValueError(f"ONNX model missing required metadata key {required_key!r}")

        kind = meta["kind"]
        labels = json.loads(meta["labels"])
        dim = int(meta["dim"])
        opset_version = int(meta["opset_version"]) if "opset_version" in meta else None

        calibrator_method: str | None = None
        isotonic: IsotonicCalibration | None = None
        if "calibrator" in meta:
            cal_data = json.loads(meta["calibrator"])
            calibrator_method = cal_data.get("method")
            if calibrator_method == "isotonic":
                isotonic = IsotonicCalibration.from_dict(cal_data)

        return cls(
            session,
            kind=kind,
            labels=labels,
            dim=dim,
            calibrator_method=calibrator_method,
            isotonic=isotonic,
            opset_version=opset_version,
        )

    def _run_batch(self, batch: np.ndarray) -> list[list[float]]:
        raw_out = self._session.run([self._output_name], {self._input_name: batch})[0]
        probs = raw_out.tolist()
        if self._isotonic is not None:
            probs = self._isotonic.apply(probs)
        return probs

    def iter_predict_proba(
        self,
        vectors: Iterable[Any],
        *,
        level: Any = "sentence",
        batch_size: int = _DEFAULT_BATCH_SIZE,
    ) -> Iterator[list[float]]:
        """Stream per-sentence probability rows in O(batch_size * dim) float32 chunks (I2)."""
        _check_sentence_level(level)
        chunk_size = _validate_batch_size(batch_size)
        if isinstance(vectors, (str, bytes)):
            raise ValueError(
                f"expected iterable of sentence vectors, got {type(vectors).__name__}"
            )
        return self._iter_predict_proba_chunks(vectors, level=level, batch_size=chunk_size)

    def _iter_predict_proba_chunks(
        self,
        vectors: Iterable[Any],
        *,
        level: Any,
        batch_size: int,
    ) -> Iterator[list[float]]:
        np = sys.modules.get("numpy")
        if np is not None and isinstance(vectors, np.ndarray):
            if vectors.ndim != 2 or vectors.shape[0] == 0:
                batch = validate_sentence_batch(vectors, self.dim, level=level)
                if batch.shape[0] == 0:
                    return
                yield from self._run_batch(batch)
                return
            for start in range(0, vectors.shape[0], batch_size):
                batch = validate_sentence_batch(
                    vectors[start : start + batch_size], self.dim, level=level
                )
                yield from self._run_batch(batch)
            return

        it = iter(vectors)
        while True:
            chunk = list(itertools.islice(it, batch_size))
            if not chunk:
                break
            batch = validate_sentence_batch(chunk, self.dim, level=level)
            yield from self._run_batch(batch)

    def predict_proba(
        self,
        vectors: Iterable[Any],
        *,
        level: Any = "sentence",
        batch_size: int | None = None,
    ) -> list[list[float]]:
        if batch_size is not None:
            return list(self.iter_predict_proba(vectors, level=level, batch_size=batch_size))
        _check_sentence_level(level)
        if isinstance(vectors, (str, bytes)):
            raise ValueError(
                f"expected iterable of sentence vectors, got {type(vectors).__name__}"
            )
        np = sys.modules.get("numpy")
        if np is not None and isinstance(vectors, np.ndarray):
            if vectors.ndim == 2 and vectors.shape[0] > _DEFAULT_BATCH_SIZE:
                return list(
                    self.iter_predict_proba(
                        vectors, level=level, batch_size=_DEFAULT_BATCH_SIZE
                    )
                )
        elif isinstance(vectors, (list, tuple)):
            if len(vectors) > _DEFAULT_BATCH_SIZE:
                return list(
                    self.iter_predict_proba(
                        vectors, level=level, batch_size=_DEFAULT_BATCH_SIZE
                    )
                )
        else:
            return list(
                self.iter_predict_proba(
                    vectors, level=level, batch_size=_DEFAULT_BATCH_SIZE
                )
            )
        batch = validate_sentence_batch(vectors, self.dim, level=level)
        if batch.shape[0] == 0:
            return []
        return self._run_batch(batch)

    def predict(
        self,
        vectors: Iterable[Any],
        *,
        level: Any = "sentence",
        batch_size: int | None = None,
    ) -> list[str]:
        return [
            self.labels[max(range(len(p)), key=p.__getitem__)]
            for p in self.predict_proba(vectors, level=level, batch_size=batch_size)
        ]

    def predict_one(self, vector: Any, *, level: Any = "sentence") -> tuple[str, float, list[float]]:
        _check_sentence_level(level)
        arr = _validate_vector(vector, self.dim).reshape(1, self.dim)
        raw_out = self._session.run([self._output_name], {self._input_name: arr})[0]
        probs = [float(v) for v in raw_out[0]]
        if self._isotonic is not None:
            probs = self._isotonic.apply([probs])[0]
        best_idx = max(range(len(probs)), key=probs.__getitem__)
        return self.labels[best_idx], probs[best_idx], probs


@dataclass(frozen=True)
class BenchmarkResult:
    kind: str
    dim: int
    num_labels: int
    n_sentences: int
    warmup: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float
    threshold_ms: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dim": self.dim,
            "num_labels": self.num_labels,
            "n_sentences": self.n_sentences,
            "warmup": self.warmup,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "threshold_ms": self.threshold_ms,
            "passed": self.passed,
        }


def benchmark_inference(
    classifier: OnnxClassifier,
    *,
    n_sentences: int = 200,
    warmup: int = 20,
    seed: int = 0,
    threshold_ms: float = 5.0,
) -> BenchmarkResult:
    """Measure single-sentence CPU inference latency on deterministic seeded float32 vectors."""
    if _is_bool(n_sentences) or not isinstance(n_sentences, int) or n_sentences < 1:
        raise ValueError(f"n_sentences must be >= 1, got {n_sentences!r}")
    if _is_bool(warmup) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")
    if _is_bool(threshold_ms) or not math.isfinite(float(threshold_ms)) or float(threshold_ms) <= 0.0:
        raise ValueError(f"threshold_ms must be > 0, got {threshold_ms!r}")

    np = _import_numpy()
    rng = np.random.default_rng(seed)
    vectors = rng.normal(0.0, 1.0, size=(warmup + n_sentences, classifier.dim)).astype(np.float32)

    for i in range(warmup):
        classifier.predict_one(vectors[i])

    latencies_ms = np.empty(n_sentences, dtype=np.float64)
    for i in range(n_sentences):
        vec = vectors[warmup + i]
        t0 = time.perf_counter()
        classifier.predict_one(vec)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(latencies_ms))
    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    max_ms = float(np.max(latencies_ms))
    thresh = float(threshold_ms)
    passed = (median_ms < thresh) and (p95_ms < thresh)

    return BenchmarkResult(
        kind=classifier.kind,
        dim=classifier.dim,
        num_labels=len(classifier.labels),
        n_sentences=n_sentences,
        warmup=warmup,
        mean_ms=mean_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        max_ms=max_ms,
        threshold_ms=thresh,
        passed=passed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.onnx_export")
    parser.add_argument("--model", required=True, help="Path to saved PT-02 model JSON")
    parser.add_argument("--out", required=True, help="Destination path for .onnx file")
    parser.add_argument("--calibrator", help="Optional path to saved PT-04 calibrator JSON")
    parser.add_argument("--benchmark", action="store_true", help="Run single-sentence latency benchmark")
    parser.add_argument("--n-sentences", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold-ms", type=float, default=5.0)
    args = parser.parse_args(argv)

    model = load_model(args.model)
    calibrator = load_calibrator(args.calibrator) if args.calibrator else None
    export_meta = export_onnx(model, args.out, calibrator=calibrator)

    summary: dict[str, Any] = {"export": export_meta.to_dict()}
    if args.benchmark:
        clf = OnnxClassifier.load(args.out, intra_op_num_threads=1)
        bench = benchmark_inference(
            clf,
            n_sentences=args.n_sentences,
            warmup=args.warmup,
            seed=args.seed,
            threshold_ms=args.threshold_ms,
        )
        summary["benchmark"] = bench.to_dict()

    json.dump(summary, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
