"""LY-01 / PT-05 production serve-bundle FastPath adapter and live GPU benchmark.

Loads ``mv135-production-bundle/1`` metadata and calibration in Gate Python
with zero top-level ``numpy``, ``torch``, ``transformers``, or ``onnxruntime``
imports (I9 import hygiene; ``numpy`` is imported lazily inside calibration and
scoring paths), applies D-191 Option A mark threshold overrides by default,
calibrates role and mark logits, and adapts any ``score_fn(texts)`` into a
``FastPath``-compatible ``classify_fn(nodes, embeddings) -> tuple[Signal, ...]``
emitting I4-compliant provisional ``move`` signals.

``G-04`` passed in ``D-194``; the production caller is
``service/live_analysis_server.py``.

Scale: ``iter_predict_bundle_texts`` (and optional ``batch_size`` on
``predict_bundle_texts`` / ``make_bundle_fast_path_classifier``) streams inputs
in bounded ``O(batch_size)`` chunks, verified at 10,000-sentence streaming scale.

Live GPU benchmark CLI (run in ``TRAIN_PYTHON`` under a ``gq`` GPU lease)::

    python3 -m analysis.bundle_fast_path bench \\
        --bundle /work/embed-write/output/moves/mv135p-r313/bundle \\
        --out /work/embed-write/output/moves/mv135p-r313/bench_live.json \\
        [--precision bf16|fp32]
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import sys
import time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Sequence, Sized

from analysis.fast_path import DirtyNode
from analysis.signals import Signal

if TYPE_CHECKING:
    import numpy as np

REPO = Path(__file__).resolve().parents[1]
BUNDLE_SCHEMA = "mv135-production-bundle/1"
D191_MARK_THRESHOLD_OVERRIDES: dict[str, float] = {
    "states_own_conclusion": 0.50,
}

_LOG_CLIP_EPS = 1e-12

_SYNTH_WORDS: tuple[str, ...] = (
    "kettle", "timber", "lantern", "pebble", "meadow", "harbor", "cedar", "ribbon",
    "copper", "willow", "granite", "canvas", "orchard", "compass", "quartz", "velvet",
    "brook", "anvil", "clover", "marble", "thistle", "saddle", "burlap", "shingle",
    "sparrow", "flannel", "walnut", "mortar", "cinder", "fennel", "barley", "trestle",
    "linden", "pewter", "garnet", "cobalt", "sorrel", "wicker", "jasper", "tallow",
    "alder", "brazier", "citron", "damask", "ermine", "flagon", "gimble", "heather",
)


def _import_numpy() -> Any:
    import numpy as np

    return np


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_non_empty_str_list(val: object, name: str) -> tuple[str, ...]:
    if not isinstance(val, list) or not val or not all(isinstance(x, str) and x.strip() for x in val):
        raise ValueError(f"{name} must be a non-empty list of non-empty strings")
    if len(set(val)) != len(val):
        raise ValueError(f"{name} must not contain duplicate entries")
    return tuple(val)


def _freeze_nested_mapping(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, Mapping):
            frozen[k] = _freeze_nested_mapping(v)
        elif isinstance(v, list):
            frozen[k] = tuple(v)
        else:
            frozen[k] = v
    return MappingProxyType(frozen)


def _check_safe_output_path(out_path: Path | str) -> Path:
    p = Path(out_path)
    resolved = p.resolve()
    if resolved.is_relative_to(REPO) and not resolved.is_relative_to(REPO / "output"):
        raise ValueError(
            f"refused: benchmark output path {p} lies inside tracked repository files (use output/...)"
        )
    return p


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with part.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


@dataclass(frozen=True)
class BundleMetadata:
    """Immutable metadata and calibration parameters for an ``mv135-production-bundle/1``."""

    schema: str
    bundle_dir: Path
    bundle_sha256: str
    manifest_sha256: str
    calibration_sha256: str
    role_classes: tuple[str, ...]
    marks: tuple[str, ...]
    temperatures: Mapping[str, float]
    role_accept_tau: float | None
    mark_thresholds: Mapping[str, float]
    applied_overrides: Mapping[str, float]
    encoder: Mapping[str, Any]
    input_config: Mapping[str, Any]
    dropout: float


@dataclass(frozen=True)
class BundlePrediction:
    """Calibrated per-node prediction produced from a serve-bundle scorer."""

    node_id: str
    role_label: str
    role_confidence: float
    role_accepted: bool
    role_probs: Mapping[str, float]
    marks: Mapping[str, Mapping[str, Any]]


def load_bundle_metadata(
    bundle_dir: Path | str,
    *,
    apply_d191_overrides: bool = True,
) -> BundleMetadata:
    """Load and validate ``bundle_manifest.json`` and ``calibration.json`` from a bundle directory.

    Applies ``D191_MARK_THRESHOLD_OVERRIDES`` (``states_own_conclusion = 0.50``) by default.
    """
    bdir = Path(bundle_dir).resolve()
    manifest_path = bdir / "bundle_manifest.json"
    cal_path = bdir / "calibration.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing bundle_manifest.json in {bdir}")
    if not cal_path.is_file():
        raise ValueError(f"missing calibration.json in {bdir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("bundle_manifest.json must be a JSON object")
    if not isinstance(calibration, dict):
        raise ValueError("calibration.json must be a JSON object")

    schema = manifest.get("schema")
    if schema != BUNDLE_SCHEMA:
        raise ValueError(f"unsupported bundle_manifest schema {schema!r}; expected {BUNDLE_SCHEMA!r}")
    if calibration.get("schema") != BUNDLE_SCHEMA:
        raise ValueError(
            f"unsupported calibration schema {calibration.get('schema')!r}; expected {BUNDLE_SCHEMA!r}"
        )

    bundle_sha256 = manifest.get("bundle_sha256")
    if not isinstance(bundle_sha256, str) or not bundle_sha256.strip():
        raise ValueError("bundle_manifest.json missing valid bundle_sha256")

    role_classes = _check_non_empty_str_list(manifest.get("role_classes"), "role_classes")
    if len(role_classes) < 2 or "other" not in role_classes:
        raise ValueError("role_classes must contain at least 2 classes including 'other'")
    marks = _check_non_empty_str_list(manifest.get("marks"), "marks")

    raw_temps = calibration.get("temperatures")
    if not isinstance(raw_temps, dict):
        raise ValueError("calibration.json missing temperatures mapping")
    required_heads = ("role", *marks)
    temps: dict[str, float] = {}
    for head in required_heads:
        if head not in raw_temps:
            raise ValueError(f"calibration.json temperatures missing head {head!r}")
        t_val = raw_temps[head]
        if not _is_finite_number(t_val) or float(t_val) <= 0.0:
            raise ValueError(f"calibration.json temperature for {head!r} must be finite and > 0")
        temps[head] = float(t_val)

    if "role_accept_tau" not in calibration:
        raise ValueError("calibration.json missing role_accept_tau")
    raw_tau = calibration["role_accept_tau"]
    if raw_tau is None:
        role_accept_tau: float | None = None
    elif _is_finite_number(raw_tau) and 0.0 < float(raw_tau) <= 1.0:
        role_accept_tau = float(raw_tau)
    else:
        raise ValueError(f"role_accept_tau must be None or in (0, 1], got {raw_tau!r}")

    raw_thresholds = calibration.get("mark_thresholds")
    if not isinstance(raw_thresholds, dict):
        raise ValueError("calibration.json missing mark_thresholds mapping")
    thresholds: dict[str, float] = {}
    for mark in marks:
        if mark not in raw_thresholds:
            raise ValueError(f"calibration.json mark_thresholds missing mark {mark!r}")
        thr_val = raw_thresholds[mark]
        if not _is_finite_number(thr_val) or not (0.0 < float(thr_val) < 1.0):
            raise ValueError(f"mark threshold for {mark!r} must be strictly in (0, 1)")
        thresholds[mark] = float(thr_val)

    applied_overrides: dict[str, float] = {}
    if apply_d191_overrides:
        for mark, override_thr in D191_MARK_THRESHOLD_OVERRIDES.items():
            if mark in thresholds:
                thresholds[mark] = float(override_thr)
                applied_overrides[mark] = float(override_thr)

    encoder_cfg = manifest.get("encoder")
    if encoder_cfg is None:
        encoder_cfg = {}
    elif not isinstance(encoder_cfg, dict):
        raise ValueError("bundle_manifest.json encoder must be a JSON object")

    input_cfg = manifest.get("input")
    if input_cfg is None:
        input_cfg = {}
    elif not isinstance(input_cfg, dict):
        raise ValueError("bundle_manifest.json input must be a JSON object")

    dropout_raw = manifest.get("dropout", 0.1)
    if not _is_finite_number(dropout_raw) or not (0.0 <= float(dropout_raw) < 1.0):
        raise ValueError(f"dropout must be in [0, 1), got {dropout_raw!r}")

    return BundleMetadata(
        schema=schema,
        bundle_dir=bdir,
        bundle_sha256=bundle_sha256,
        manifest_sha256=_sha256_file(manifest_path),
        calibration_sha256=_sha256_file(cal_path),
        role_classes=role_classes,
        marks=marks,
        temperatures=MappingProxyType(temps),
        role_accept_tau=role_accept_tau,
        mark_thresholds=MappingProxyType(thresholds),
        applied_overrides=MappingProxyType(applied_overrides),
        encoder=_freeze_nested_mapping(encoder_cfg),
        input_config=_freeze_nested_mapping(input_cfg),
        dropout=float(dropout_raw),
    )


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def calibrate_role_logits(
    logits: Sequence[float] | np.ndarray,
    *,
    temperature: float,
    tau: float | None,
) -> tuple[np.ndarray, int, float, bool]:
    """Apply numerically stable temperature-scaled softmax to 1-D role logits.

    Returns ``(probs, best_index, confidence, accepted)`` where
    ``accepted = bool(tau is not None and confidence >= tau)``.
    """
    if not _is_finite_number(temperature) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if tau is not None and (not _is_finite_number(tau) or not (0.0 < float(tau) <= 1.0)):
        raise ValueError(f"tau must be None or in (0, 1], got {tau!r}")

    np = _import_numpy()
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"role logits must be a non-empty 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("role logits contain non-finite values")

    scaled = arr / float(temperature)
    shifted = scaled - float(np.max(scaled))
    exps = np.exp(shifted)
    probs = exps / float(np.sum(exps))
    best_index = int(np.argmax(probs))
    confidence = float(probs[best_index])
    accepted = bool(tau is not None and confidence >= float(tau))
    return probs, best_index, confidence, accepted


def apply_mark_thresholds(
    logits_or_probs: Mapping[str, Any],
    *,
    temperatures: Mapping[str, float],
    thresholds: Mapping[str, float],
    is_logits: bool = True,
) -> dict[str, dict[str, Any]]:
    """Calibrate per-mark logits or probabilities and apply mark thresholds.

    Accepts either scalar binary logits/probabilities or 2-class ``[no, yes]``
    logit/probability pairs for each mark in ``thresholds``.
    """
    np = _import_numpy()
    out: dict[str, dict[str, Any]] = {}
    for mark, thr in thresholds.items():
        if mark not in logits_or_probs:
            raise ValueError(f"missing mark value for {mark!r}")
        if mark not in temperatures:
            raise ValueError(f"missing temperature for mark {mark!r}")
        temp = temperatures[mark]
        if not _is_finite_number(temp) or float(temp) <= 0.0:
            raise ValueError(f"temperature for {mark!r} must be finite and > 0")
        if not _is_finite_number(thr) or not (0.0 < float(thr) < 1.0):
            raise ValueError(f"threshold for {mark!r} must be strictly in (0, 1)")

        raw = logits_or_probs[mark]
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite value for mark {mark!r}")

        t_f = float(temp)
        thr_f = float(thr)

        if is_logits:
            if arr.ndim == 0:
                p_yes = _stable_sigmoid(float(arr) / t_f)
            elif arr.ndim == 1 and arr.size == 2:
                p_yes = _stable_sigmoid(float(arr[1] - arr[0]) / t_f)
            else:
                raise ValueError(
                    f"mark {mark!r} logits must be scalar or shape (2,), got shape {arr.shape}"
                )
        else:
            if arr.ndim == 0:
                p_raw = float(arr)
                if not (0.0 <= p_raw <= 1.0):
                    raise ValueError(f"mark {mark!r} probability {p_raw!r} outside [0, 1]")
                if t_f == 1.0:
                    p_yes = p_raw
                else:
                    p_pair = np.clip(np.array([1.0 - p_raw, p_raw], dtype=np.float64), _LOG_CLIP_EPS, 1.0)
                    scaled = np.log(p_pair) / t_f
                    scaled -= float(np.max(scaled))
                    exps = np.exp(scaled)
                    p_yes = float(exps[1] / np.sum(exps))
            elif arr.ndim == 1 and arr.size == 2:
                if np.any(arr < 0.0) or np.any(arr > 1.0):
                    raise ValueError(f"mark {mark!r} probabilities outside [0, 1]")
                if t_f == 1.0:
                    total = float(arr[0] + arr[1])
                    p_yes = float(arr[1] / total) if total > 0.0 else 0.0
                else:
                    p_pair = np.clip(arr, _LOG_CLIP_EPS, 1.0)
                    scaled = np.log(p_pair) / t_f
                    scaled -= float(np.max(scaled))
                    exps = np.exp(scaled)
                    p_yes = float(exps[1] / np.sum(exps))
            else:
                raise ValueError(
                    f"mark {mark!r} probabilities must be scalar or shape (2,), got shape {arr.shape}"
                )

        out[mark] = {
            "p": float(p_yes),
            "positive": bool(p_yes >= thr_f),
            "threshold": thr_f,
        }
    return out


def _extract_batch_logits(
    raw_outputs: Any,
    n_items: int,
    metadata: BundleMetadata,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Normalize ``score_fn(texts)`` output into ``(role_logits[N, K], mark_logits_by_name)``."""
    np = _import_numpy()
    n_roles = len(metadata.role_classes)
    if isinstance(raw_outputs, Mapping):
        if "role" not in raw_outputs:
            raise ValueError("score_fn mapping output must contain 'role' logits")
        role_arr = np.asarray(raw_outputs["role"], dtype=np.float64)
        if role_arr.shape != (n_items, n_roles):
            raise ValueError(
                f"role logits shape {role_arr.shape} != expected {(n_items, n_roles)}"
            )
        marks_src = raw_outputs.get("marks", raw_outputs)
        mark_arrays: dict[str, np.ndarray] = {}
        if isinstance(marks_src, Mapping):
            for m in metadata.marks:
                if m in marks_src:
                    m_arr = np.asarray(marks_src[m], dtype=np.float64)
                    if m_arr.ndim == 0 or m_arr.shape[0] != n_items:
                        raise ValueError(
                            f"mark {m!r} logits shape {m_arr.shape} incompatible with batch size {n_items}"
                        )
                    mark_arrays[m] = m_arr
        return role_arr, mark_arrays

    if isinstance(raw_outputs, Sequence) and not isinstance(raw_outputs, (str, bytes)):
        if len(raw_outputs) != n_items:
            raise ValueError(f"score_fn sequence length {len(raw_outputs)} != expected {n_items}")
        role_rows: list[np.ndarray] = []
        per_mark: dict[str, list[Any]] = {m: [] for m in metadata.marks}
        has_marks = False
        for item in raw_outputs:
            if not isinstance(item, Mapping):
                raise ValueError("each item in score_fn sequence output must be a mapping")
            r_raw = item.get("role", item.get("role_logits"))
            if r_raw is None:
                raise ValueError("score_fn item missing 'role' or 'role_logits'")
            r_vec = np.asarray(r_raw, dtype=np.float64)
            if r_vec.shape != (n_roles,):
                raise ValueError(f"role logits item shape {r_vec.shape} != expected {(n_roles,)}")
            role_rows.append(r_vec)
            m_map = item.get("marks", item.get("mark_logits"))
            if isinstance(m_map, Mapping):
                has_marks = True
                for m in metadata.marks:
                    if m in m_map:
                        per_mark[m].append(m_map[m])
        role_arr = np.stack(role_rows, axis=0) if role_rows else np.zeros((0, n_roles), dtype=np.float64)
        mark_arrays = {}
        if has_marks:
            for m, vals in per_mark.items():
                if len(vals) == n_items:
                    mark_arrays[m] = np.asarray(vals, dtype=np.float64)
        return role_arr, mark_arrays

    raise TypeError(f"unsupported score_fn return type {type(raw_outputs).__name__}")


def _validate_batch_size(batch_size: object) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    return batch_size


def _check_not_bare_str_or_bytes(value: object, name: str) -> None:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of strings, not {type(value).__name__}")


def _predict_bundle_chunk(
    text_chunk: list[str],
    id_chunk: list[str],
    score_fn: Callable[[list[str]], Any],
    metadata: BundleMetadata,
) -> list[BundlePrediction]:
    raw_outputs = score_fn(text_chunk)
    role_arr, mark_arrays = _extract_batch_logits(raw_outputs, len(text_chunk), metadata)
    role_temp = metadata.temperatures["role"]
    role_tau = metadata.role_accept_tau

    predictions: list[BundlePrediction] = []
    for idx, node_id in enumerate(id_chunk):
        probs, best_idx, conf, accepted = calibrate_role_logits(
            role_arr[idx],
            temperature=role_temp,
            tau=role_tau,
        )
        role_probs = MappingProxyType(
            {cls: float(probs[c_i]) for c_i, cls in enumerate(metadata.role_classes)}
        )
        marks_out: dict[str, Any] = {}
        if mark_arrays:
            present_thresholds = {
                m: metadata.mark_thresholds[m] for m in metadata.marks if m in mark_arrays
            }
            if present_thresholds:
                row_marks = {m: mark_arrays[m][idx] for m in present_thresholds}
                calibrated_marks = apply_mark_thresholds(
                    row_marks,
                    temperatures=metadata.temperatures,
                    thresholds=present_thresholds,
                    is_logits=True,
                )
                marks_out = {m: MappingProxyType(v) for m, v in calibrated_marks.items()}
        predictions.append(
            BundlePrediction(
                node_id=node_id,
                role_label=metadata.role_classes[best_idx],
                role_confidence=conf,
                role_accepted=accepted,
                role_probs=role_probs,
                marks=MappingProxyType(marks_out),
            )
        )
    return predictions


def iter_predict_bundle_texts(
    texts: Iterable[str],
    score_fn: Callable[[list[str]], Any],
    *,
    metadata: BundleMetadata,
    node_ids: Iterable[str] | None = None,
    batch_size: int = 256,
) -> Iterator[BundlePrediction]:
    """Stream calibrated ``BundlePrediction`` objects in bounded ``O(batch_size)`` chunks.

    Preserves exact bit-for-bit parity with ``predict_bundle_texts`` while capping
    each ``score_fn`` invocation to at most ``batch_size`` texts.
    """
    if not callable(score_fn):
        raise TypeError("score_fn must be callable")
    if not isinstance(metadata, BundleMetadata):
        raise TypeError("metadata must be a BundleMetadata instance")
    chunk_size = _validate_batch_size(batch_size)
    _check_not_bare_str_or_bytes(texts, "texts")
    if node_ids is not None:
        _check_not_bare_str_or_bytes(node_ids, "node_ids")
        if isinstance(texts, Sized) and isinstance(node_ids, Sized) and len(texts) != len(node_ids):
            raise ValueError("node_ids length must match texts length")

    def _stream() -> Iterator[BundlePrediction]:
        text_iter = iter(texts)
        id_iter = None if node_ids is None else iter(node_ids)
        offset = 0
        while True:
            text_chunk = list(islice(text_iter, chunk_size))
            if not text_chunk:
                if id_iter is not None:
                    try:
                        next(id_iter)
                    except StopIteration:
                        pass
                    else:
                        raise ValueError("node_ids length must match texts length")
                break
            if id_iter is None:
                id_chunk = [f"node_{offset + i}" for i in range(len(text_chunk))]
            else:
                id_chunk = list(islice(id_iter, len(text_chunk)))
                if len(id_chunk) != len(text_chunk):
                    raise ValueError("node_ids length must match texts length")
            yield from _predict_bundle_chunk(text_chunk, id_chunk, score_fn, metadata)
            offset += len(text_chunk)

    return _stream()


def predict_bundle_texts(
    texts: Iterable[str],
    score_fn: Callable[[list[str]], Any],
    *,
    metadata: BundleMetadata,
    node_ids: Iterable[str] | None = None,
    batch_size: int | None = None,
) -> tuple[BundlePrediction, ...]:
    """Run ``score_fn`` on ``texts`` and return calibrated ``BundlePrediction`` objects.

    When ``batch_size`` is ``None``, calls ``score_fn`` once on all texts; when set,
    chunks ``score_fn`` calls to at most ``batch_size`` texts per call via
    ``iter_predict_bundle_texts``.
    """
    if not callable(score_fn):
        raise TypeError("score_fn must be callable")
    if not isinstance(metadata, BundleMetadata):
        raise TypeError("metadata must be a BundleMetadata instance")
    _check_not_bare_str_or_bytes(texts, "texts")
    if node_ids is not None:
        _check_not_bare_str_or_bytes(node_ids, "node_ids")

    if batch_size is not None:
        chunk_size = _validate_batch_size(batch_size)
        return tuple(
            iter_predict_bundle_texts(
                texts,
                score_fn,
                metadata=metadata,
                node_ids=node_ids,
                batch_size=chunk_size,
            )
        )

    text_list = list(texts)
    if node_ids is None:
        if not text_list:
            return ()
        ids = [f"node_{i}" for i in range(len(text_list))]
    else:
        ids = list(node_ids)
        if len(ids) != len(text_list):
            raise ValueError("node_ids length must match texts length")
        if not text_list:
            return ()

    return tuple(_predict_bundle_chunk(text_list, ids, score_fn, metadata))


def make_bundle_fast_path_classifier(
    score_fn: Callable[[list[str]], Any],
    *,
    metadata: BundleMetadata,
    method_ref: str,
    clock: Callable[[], str] | None = None,
    batch_size: int | None = None,
) -> Callable[[tuple[DirtyNode, ...], Any], tuple[Signal, ...]]:
    """Return a ``FastPath``-compatible ``classify_fn(nodes, embeddings) -> tuple[Signal, ...]``.

    Emits I4-compliant provisional ``move`` ``Signal``s calibrated with
    ``metadata.temperatures['role']`` and ``metadata.role_accept_tau``.
    ``G-04`` passed in ``D-194``; production caller is
    ``service/live_analysis_server.py``. When ``batch_size`` is set, chunks
    ``score_fn`` calls to at most ``batch_size`` texts per call.
    """
    if not callable(score_fn):
        raise TypeError("score_fn must be callable")
    if not isinstance(metadata, BundleMetadata):
        raise TypeError("metadata must be a BundleMetadata instance")
    if not isinstance(method_ref, str) or not method_ref.strip():
        raise ValueError("method_ref must be a non-empty string")
    if clock is not None and not callable(clock):
        raise TypeError("clock must be callable or None")
    validated_batch_size = None if batch_size is None else _validate_batch_size(batch_size)
    time_fn = _utc_now_iso if clock is None else clock

    def classify_fn(nodes: tuple[DirtyNode, ...], embeddings: Any) -> tuple[Signal, ...]:
        del embeddings  # serve bundle encodes raw node text directly
        node_tuple = tuple(nodes)
        if not node_tuple:
            return ()
        predictions = predict_bundle_texts(
            [n.text for n in node_tuple],
            score_fn,
            metadata=metadata,
            node_ids=[n.node_id for n in node_tuple],
            batch_size=validated_batch_size,
        )
        computed_at = time_fn()
        return tuple(
            Signal(
                node_id=node.node_id,
                level=node.level,
                kind="move",
                value=pred.role_label,
                confidence=pred.role_confidence,
                method_ref=method_ref,
                layer="provisional",
                computed_at=computed_at,
            )
            for node, pred in zip(node_tuple, predictions, strict=True)
        )

    return classify_fn


def _make_synthetic_sentences(count: int, *, words_per_sentence: int = 16, seed: int = 313717) -> list[str]:
    """Generate deterministic newly invented synthetic sentences (never corpus text)."""
    np = _import_numpy()
    rng = np.random.default_rng(seed)
    sentences: list[str] = []
    for _ in range(count):
        idxs = rng.integers(0, len(_SYNTH_WORDS), size=words_per_sentence)
        words = [_SYNTH_WORDS[int(i)] for i in idxs]
        words[0] = words[0].capitalize()
        sentences.append(" ".join(words) + ".")
    return sentences


def benchmark_bundle_gpu(
    bundle_dir: Path | str,
    out_path: Path | str,
    *,
    batch_sizes: Sequence[int] = (1, 16),
    warmup: int = 5,
    repeats: int = 20,
    precision: str = "bf16",
) -> dict[str, Any]:
    """Run an offline warm GPU inference benchmark on an ``mv135-production-bundle/1``.

    Lazy-imports ``torch``, ``transformers``, ``safetensors``, and ``tokenizers`` inside
    this function only so Gate Python never imports ``torch``.
    Writes atomic JSON to ``out_path`` and refuses any tracked repository path outside ``output/``.
    """
    safe_out = _check_safe_output_path(out_path)
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")
    if not batch_sizes or any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in batch_sizes):
        raise ValueError("batch_sizes must be a non-empty sequence of positive integers")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    metadata = load_bundle_metadata(bundle_dir)
    bdir = metadata.bundle_dir

    # Enforce I9 offline execution before importing transformers
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    np = _import_numpy()
    import tokenizers
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for benchmark_bundle_gpu")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    attention = str(metadata.encoder.get("attention", "sdpa"))
    max_tokens = int(metadata.input_config.get("max_tokens", 2048))

    config = AutoConfig.from_pretrained(bdir, local_files_only=True)
    encoder = AutoModel.from_config(config, dtype=torch.float32, attn_implementation=attention)
    head_classes: dict[str, int] = {
        "role": len(metadata.role_classes),
        **{m: 2 for m in metadata.marks},
    }

    class _MultiHeadTagger(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(metadata.dropout)
            self.heads = torch.nn.ModuleDict(
                {
                    h: torch.nn.Linear(encoder.config.hidden_size, n_cls)
                    for h, n_cls in head_classes.items()
                }
            )

        def forward(self, ids: torch.Tensor, marks: torch.Tensor, use_bf16: bool) -> dict[str, torch.Tensor]:
            cast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast:
                states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
            pooled = self.drop(states[marks].float())
            return {h: layer(pooled) for h, layer in self.heads.items()}

    net = _MultiHeadTagger()
    weights_path = bdir / "model.safetensors"
    if not weights_path.is_file():
        raise ValueError(f"missing model.safetensors in {bdir}")
    state = load_file(str(weights_path), device="cpu")
    net.load_state_dict(state, strict=True)
    del state

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    net = net.to(device)
    net.eval()

    tok = tokenizers.Tokenizer.from_file(str(bdir / "tokenizer.json"))
    raw_cls_id = getattr(config, "cls_token_id", None)
    raw_sep_id = getattr(config, "sep_token_id", None)
    cls_id = int(50281 if raw_cls_id is None else raw_cls_id)
    sep_id = int(50282 if raw_sep_id is None else raw_sep_id)
    use_bf16 = precision == "bf16"

    batch_results: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for bsize in batch_sizes:
            synth_sents = _make_synthetic_sentences(bsize, words_per_sentence=16, seed=313717 + bsize)
            ids_list: list[int] = [cls_id]
            marks_list: list[int] = []
            for sent in synth_sents:
                s_ids = tok.encode(sent, add_special_tokens=False).ids
                if len(ids_list) + len(s_ids) + 1 > max_tokens:
                    raise ValueError(f"synthetic batch_size={bsize} exceeds max_tokens={max_tokens}")
                ids_list.extend(s_ids)
                ids_list.append(sep_id)
                marks_list.append(len(ids_list) - 1)

            ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
            marks_t = torch.tensor(marks_list, dtype=torch.long, device=device)

            for _ in range(warmup):
                out_map = net(ids_t, marks_t, use_bf16)
                _ = out_map["role"].detach().cpu().numpy()
            torch.cuda.synchronize(device)

            total_ms_samples: list[float] = []
            per_sent_ms_samples: list[float] = []
            for _ in range(repeats):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                out_map = net(ids_t, marks_t, use_bf16)
                # Copy logits to host so timing reflects end-to-end synchronous GPU inference
                _ = {h: v.detach().cpu().numpy() for h, v in out_map.items()}
                torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                total_ms_samples.append(elapsed_ms)
                per_sent_ms_samples.append(elapsed_ms / float(bsize))

            arr_tot = np.asarray(total_ms_samples, dtype=np.float64)
            arr_sent = np.asarray(per_sent_ms_samples, dtype=np.float64)
            batch_results[str(bsize)] = {
                "batch_size": int(bsize),
                "n_tokens": len(ids_list),
                "warmup": int(warmup),
                "repeats": int(repeats),
                "batch_total_ms": {
                    "median": round(float(np.median(arr_tot)), 4),
                    "p95": round(float(np.percentile(arr_tot, 95)), 4),
                    "mean": round(float(np.mean(arr_tot)), 4),
                    "min": round(float(np.min(arr_tot)), 4),
                    "max": round(float(np.max(arr_tot)), 4),
                },
                "ms_per_sentence": {
                    "median": round(float(np.median(arr_sent)), 4),
                    "p95": round(float(np.percentile(arr_sent, 95)), 4),
                    "mean": round(float(np.mean(arr_sent)), 4),
                    "min": round(float(np.min(arr_sent)), 4),
                    "max": round(float(np.max(arr_sent)), 4),
                },
            }

    torch.cuda.synchronize(device)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)

    result: dict[str, Any] = {
        "schema": "mv135-bundle-bench-live/1",
        "bundle_schema": metadata.schema,
        "bundle_sha256": metadata.bundle_sha256,
        "manifest_sha256": metadata.manifest_sha256,
        "calibration_sha256": metadata.calibration_sha256,
        "d191_overrides_applied": dict(metadata.applied_overrides),
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "peak_vram_mb": peak_vram_mb,
        "warmup": int(warmup),
        "repeats": int(repeats),
        "synthetic_only": True,
        "offline": True,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
        "batches": batch_results,
    }
    _atomic_write_json(safe_out, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.bundle_fast_path")
    sub = parser.add_subparsers(dest="command", required=True)
    p_bench = sub.add_parser("bench", help="Run live offline GPU latency benchmark on a serve bundle")
    p_bench.add_argument("--bundle", required=True, type=Path, help="Path to mv135-production-bundle/1 directory")
    p_bench.add_argument("--out", required=True, type=Path, help="Path to write atomic JSON benchmark output (under output/)")
    p_bench.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_bench.add_argument("--batch-sizes", default="1,16", help="Comma-separated positive batch sizes")
    p_bench.add_argument("--warmup", type=int, default=5)
    p_bench.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)

    if args.command == "bench":
        try:
            bsizes = tuple(int(x.strip()) for x in args.batch_sizes.split(",") if x.strip())
            result = benchmark_bundle_gpu(
                args.bundle,
                args.out,
                batch_sizes=bsizes,
                warmup=args.warmup,
                repeats=args.repeats,
                precision=args.precision,
            )
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
