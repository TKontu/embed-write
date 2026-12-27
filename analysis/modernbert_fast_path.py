"""LY-01 / PT-05 ModernBERT-large GPU fast-path scorer and two-tier LRU caches.

Unwired in product code by design — wired into ``service/live_analysis_server.py``
in Wave 2 (``R313/A833``).

Design invariants:
- Lazy ``torch`` / ``transformers`` / ``tokenizers`` / ``safetensors`` imports:
  importing this module in Gate Python (``.venv``) MUST leave ``"torch" not in
  sys.modules`` and perform zero network calls (invariant I9).
- Supports both the self-contained HF release package layout
  (``/work/embed-write/output/hf-rhetorical-moves-v1/``) and the backward-compatible
  ``mv135-production-bundle/1`` layout.
- Enforces D-191 Option A ``states_own_conclusion`` threshold floor
  ``max(cal_tau, 0.50)`` by default (``apply_d191_overrides=True``).
- Bounded LRU caches:
  1. ``ModernBertFastPathScorer``: dirty-section LRU keyed by
     ``(section_hash, model_version)`` (``max_sections=512``) plus paragraph-aligned
     live token windowing (``max_live_tokens=1024``, full ``max_section_tokens=4096``
     on initial load / idle).
  2. ``CachedEmbedder``: sentence/node embedding LRU keyed by
     ``(content_hash, model_id)`` (``max_entries=16_384``), encoding only cache-miss
     texts per batch call.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from analysis.bundle_fast_path import (
    BUNDLE_SCHEMA,
    BundlePrediction,
    D191_MARK_THRESHOLD_OVERRIDES,
    apply_mark_thresholds,
    calibrate_role_logits,
    load_bundle_metadata,
)
from analysis.fast_path import DirtyNode
from analysis.signals import Signal
from service.contract import node_hash

DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
VALID_OPERATING_POINTS = ("strict_5pct", "balanced_10pct")
DEFAULT_COMPILE_BUCKETS: tuple[int, ...] = (256, 512, 1024)
VALID_COMPILE_MODES: tuple[str, ...] = ("default", "reduce-overhead", "max-autotune-no-cudagraphs")
_SPAN_COMPILE_BUCKETS: tuple[int, ...] = (64, 128, 256)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _is_finite_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _check_non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_compile_buckets(buckets: Sequence[int]) -> tuple[int, ...]:
    bucket_list = list(buckets)
    if not bucket_list:
        raise ValueError("compile_buckets must be non-empty")
    prev = 0
    out: list[int] = []
    for b in bucket_list:
        if type(b) is not int or b <= 0:
            raise ValueError(f"compile_buckets entries must be positive ints, got {b!r}")
        if b <= prev:
            raise ValueError(f"compile_buckets must be strictly increasing, got {bucket_list!r}")
        out.append(b)
        prev = b
    return tuple(out)


def _validate_compile_options(
    compile_model: Any,
    compile_mode: Any,
    compile_buckets: Sequence[int],
) -> tuple[bool, str, tuple[int, ...]]:
    if type(compile_model) is not bool:
        raise ValueError(f"compile_model must be a bool, got {compile_model!r}")
    if not isinstance(compile_mode, str) or compile_mode not in VALID_COMPILE_MODES:
        raise ValueError(
            f"unsupported compile_mode {compile_mode!r}; expected one of {VALID_COMPILE_MODES}"
        )
    validated_buckets = _validate_compile_buckets(compile_buckets)
    return compile_model, compile_mode, validated_buckets


def pad_to_bucket(
    input_ids: Sequence[int],
    pad_token_id: int,
    buckets: Sequence[int] = DEFAULT_COMPILE_BUCKETS,
) -> tuple[list[int], list[int]]:
    """Right-pad ``input_ids`` to the smallest bucket ``b >= len(input_ids)``.

    If ``len(input_ids) > buckets[-1]``, returns ``(list(input_ids), [1] * len(input_ids))``
    unpadded so full-section passes (e.g. up to 4096 tokens) work without truncation.
    """
    validated_buckets = _validate_compile_buckets(buckets)
    _check_non_negative_int(pad_token_id, "pad_token_id")
    ids = list(input_ids)
    if not ids:
        raise ValueError("input_ids must be non-empty")
    n = len(ids)
    for b in validated_buckets:
        if b >= n:
            pad_n = b - n
            if pad_n == 0:
                return ids, [1] * n
            return ids + [pad_token_id] * pad_n, [1] * n + [0] * pad_n
    return ids, [1] * n


@dataclass(frozen=True)
class SectionNode:
    """A sentence/unit node inside a section for section-context scoring."""

    node_id: str
    text: str
    content_hash: str | None = None
    paragraph_id: str | None = None
    level: str = "sentence"

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise ValueError("node_id must be a nonempty string")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if not isinstance(self.level, str) or not self.level:
            raise ValueError("level must be a nonempty string")

    def resolved_hash(self) -> str:
        return self.content_hash if self.content_hash is not None else node_hash(self.text)


@dataclass(frozen=True)
class ModernBertMetadata:
    """Normalized immutable metadata for either HF release or mv135-bundle layout."""

    layout: str
    model_dir: Path
    config_or_manifest_sha256: str
    calibration_sha256: str
    operating_point: str
    apply_d191_overrides: bool
    model_version: str
    role_classes: tuple[str, ...]
    marks: tuple[str, ...]
    temperatures: Mapping[str, float]
    role_accept_tau: float
    mark_thresholds: Mapping[str, float]
    applied_overrides: Mapping[str, float]
    max_section_tokens: int
    cls_token_id: int
    sep_token_id: int
    pad_token_id: int


@dataclass(frozen=True)
class SectionCacheStats:
    """Counters for the dirty-section LRU cache."""

    hits: int
    misses: int
    evictions: int
    size: int
    max_sections: int
    forward_calls: int
    windowed_calls: int


@dataclass(frozen=True)
class EmbedCacheStats:
    """Counters for the ``CachedEmbedder`` LRU cache."""

    hits: int
    misses: int
    embed_calls: int
    evictions: int
    size: int
    max_entries: int


class ModernBertBackend(Protocol):
    """Minimal backend protocol so offline unit tests can inject a zero-torch stub."""

    cls_token_id: int
    sep_token_id: int
    pad_token_id: int
    device: str
    precision: str
    model_load_seconds: float

    def encode_text(self, text: str) -> list[int]: ...

    def warmup(self, *, seq_len: int, span_count: int) -> None: ...

    def forward_spans(
        self,
        input_ids: Sequence[int],
        span_starts: Sequence[int],
        span_ends: Sequence[int],
    ) -> tuple[list[list[float]], list[list[float]]]: ...


def compute_section_hash(
    section_id: str,
    section_heading: str,
    nodes: Sequence[SectionNode | DirtyNode],
) -> str:
    """Compute canonical section hash: ``sha256(canonical_json([id, heading, [hashes]]))``."""
    hashes = [n.resolved_hash() for n in nodes]
    canonical = json.dumps(
        [str(section_id), str(section_heading), hashes],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_hf_calibration(
    raw_cal: Mapping[str, Any],
    marks: Sequence[str],
    *,
    operating_point: str,
    apply_d191_overrides: bool,
) -> tuple[dict[str, float], float, dict[str, float], dict[str, float]]:
    if operating_point not in VALID_OPERATING_POINTS:
        raise ValueError(
            f"unsupported operating_point {operating_point!r}; expected one of {VALID_OPERATING_POINTS}"
        )

    raw_temps = raw_cal.get("temperatures")
    temps: dict[str, float] = {}
    if isinstance(raw_temps, Mapping):
        for k, v in raw_temps.items():
            if v is not None:
                temps[str(k)] = float(v)
    if "role" not in temps and raw_cal.get("t_role") is not None:
        temps["role"] = float(raw_cal["t_role"])
    if isinstance(raw_cal.get("t_marks"), Mapping):
        for k, v in raw_cal["t_marks"].items():
            if str(k) not in temps and v is not None:
                temps[str(k)] = float(v)
    temps.setdefault("role", 1.0)
    for m in marks:
        temps.setdefault(m, 1.0)
    for head, val in temps.items():
        if not _is_finite_number(val) or val <= 0.0:
            raise ValueError(f"invalid temperature for {head!r}: {val!r}")

    ops_raw = raw_cal.get("operating_points")
    ops: dict[str, dict[str, Any]] = {}
    if isinstance(ops_raw, Mapping):
        for k, v in ops_raw.items():
            if isinstance(v, Mapping):
                ops[str(k)] = dict(v)
    for src_k, dst_k in (("tau_5pct", "strict_5pct"), ("tau_10pct", "balanced_10pct")):
        if dst_k not in ops and raw_cal.get(src_k) is not None:
            sv = raw_cal[src_k]
            if isinstance(sv, Mapping) and sv.get("tau") is not None:
                ops[dst_k] = {"role_accept_tau": float(sv["tau"])}
            elif _is_finite_number(sv):
                ops[dst_k] = {"role_accept_tau": float(sv)}

    op_entry = ops.get(operating_point)
    if op_entry is not None and op_entry.get("role_accept_tau") is not None:
        role_tau = float(op_entry["role_accept_tau"])
    elif raw_cal.get("role_accept_tau") is not None:
        role_tau = float(raw_cal["role_accept_tau"])
    else:
        role_tau = 0.85 if operating_point == "strict_5pct" else 0.70
    if not _is_finite_number(role_tau) or not (0.0 < role_tau <= 1.0):
        raise ValueError(f"invalid role_accept_tau {role_tau!r}")

    raw_thr = raw_cal.get("mark_thresholds")
    thresholds: dict[str, float] = {}
    if isinstance(raw_thr, Mapping):
        for k, v in raw_thr.items():
            if v is not None:
                thresholds[str(k)] = float(v)
    if isinstance(raw_cal.get("mark_taus"), Mapping):
        for k, v in raw_cal["mark_taus"].items():
            if str(k) not in thresholds and v is not None:
                thresholds[str(k)] = float(v)
    for m in marks:
        thresholds.setdefault(m, 0.5)
    for m, val in thresholds.items():
        if not _is_finite_number(val) or not (0.0 < val < 1.0):
            raise ValueError(f"invalid threshold for mark {m!r}: {val!r}")

    applied_overrides: dict[str, float] = {}
    if apply_d191_overrides:
        for mark, floor_val in D191_MARK_THRESHOLD_OVERRIDES.items():
            if mark in thresholds:
                floored = max(float(thresholds[mark]), float(floor_val))
                if floored > thresholds[mark]:
                    thresholds[mark] = floored
                    applied_overrides[mark] = floored

    return temps, role_tau, thresholds, applied_overrides


def load_modernbert_metadata(
    model_dir: Path | str,
    *,
    operating_point: str = "strict_5pct",
    apply_d191_overrides: bool = True,
) -> ModernBertMetadata:
    """Load metadata and calibration from an HF release directory or ``mv135-production-bundle/1``."""
    if operating_point not in VALID_OPERATING_POINTS:
        raise ValueError(
            f"unsupported operating_point {operating_point!r}; expected one of {VALID_OPERATING_POINTS}"
        )

    mdir = Path(model_dir).expanduser().resolve()
    if not mdir.is_dir():
        raise FileNotFoundError(f"model directory not found: {mdir}")

    manifest_path = mdir / "bundle_manifest.json"
    config_path = mdir / "config.json"
    cal_path = mdir / "calibration.json"

    if manifest_path.is_file():
        # Backward-compatible mv135-production-bundle/1 layout
        bmeta = load_bundle_metadata(mdir, apply_d191_overrides=False)
        thresholds = dict(bmeta.mark_thresholds)
        applied_overrides: dict[str, float] = {}
        if apply_d191_overrides:
            for mark, floor_val in D191_MARK_THRESHOLD_OVERRIDES.items():
                if mark in thresholds:
                    floored = max(float(thresholds[mark]), float(floor_val))
                    if floored > thresholds[mark]:
                        thresholds[mark] = floored
                        applied_overrides[mark] = floored
        role_tau = float(bmeta.role_accept_tau if bmeta.role_accept_tau is not None else 0.85)
        max_tokens = int(bmeta.input_config.get("max_tokens", 2048))
        cls_id = 50281
        sep_id = 50282
        pad_id = 50283
        if config_path.is_file():
            cfg_obj = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(cfg_obj, dict):
                cls_id = int(cfg_obj.get("cls_token_id", cls_id))
                sep_id = int(cfg_obj.get("sep_token_id", sep_id))
                pad_id = int(cfg_obj.get("pad_token_id", pad_id))
        version_digest = _sha256_json(
            [
                "mv135-bundle",
                bmeta.manifest_sha256,
                bmeta.calibration_sha256,
                operating_point,
                bool(apply_d191_overrides),
            ]
        )
        model_version = f"mv135-bundle:{operating_point}:d191={int(apply_d191_overrides)}:{version_digest[:16]}"
        return ModernBertMetadata(
            layout="mv135-bundle",
            model_dir=mdir,
            config_or_manifest_sha256=bmeta.manifest_sha256,
            calibration_sha256=bmeta.calibration_sha256,
            operating_point=operating_point,
            apply_d191_overrides=bool(apply_d191_overrides),
            model_version=model_version,
            role_classes=bmeta.role_classes,
            marks=bmeta.marks,
            temperatures=bmeta.temperatures,
            role_accept_tau=role_tau,
            mark_thresholds=MappingProxyType(thresholds),
            applied_overrides=MappingProxyType(applied_overrides),
            max_section_tokens=max_tokens,
            cls_token_id=cls_id,
            sep_token_id=sep_id,
            pad_token_id=pad_id,
        )

    if not config_path.is_file():
        raise FileNotFoundError(
            f"model directory {mdir} missing both config.json and bundle_manifest.json"
        )
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("config.json must be a JSON object")

    raw_roles = cfg.get("role_labels") or cfg.get("role_classes")
    raw_marks = cfg.get("mark_labels") or cfg.get("marks")
    if not isinstance(raw_roles, list) or len(raw_roles) < 2:
        raise ValueError("config.json missing valid role_labels")
    if not isinstance(raw_marks, list) or not raw_marks:
        raise ValueError("config.json missing valid mark_labels")
    role_classes = tuple(str(x) for x in raw_roles)
    marks = tuple(str(x) for x in raw_marks)

    if cal_path.is_file():
        raw_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        cal_sha = _sha256_file(cal_path)
    elif isinstance(cfg.get("calibration"), dict):
        raw_cal = cfg["calibration"]
        cal_sha = _sha256_json(raw_cal)
    else:
        raise FileNotFoundError(f"missing calibration.json in {mdir} and no calibration in config.json")
    if not isinstance(raw_cal, dict):
        raise ValueError("calibration must be a JSON object")

    temps, role_tau, thresholds, applied_overrides = _normalize_hf_calibration(
        raw_cal,
        marks,
        operating_point=operating_point,
        apply_d191_overrides=apply_d191_overrides,
    )
    cfg_sha = _sha256_file(config_path)
    version_digest = _sha256_json(
        [
            "hf",
            cfg_sha,
            cal_sha,
            operating_point,
            bool(apply_d191_overrides),
        ]
    )
    model_version = f"hf:{operating_point}:d191={int(apply_d191_overrides)}:{version_digest[:16]}"
    max_tokens = int(cfg.get("max_section_tokens", cfg.get("max_tokens", 4096)))
    cls_id = int(cfg.get("cls_token_id", 50281))
    sep_id = int(cfg.get("sep_token_id", 50282))
    pad_id = int(cfg.get("pad_token_id", 50283))

    return ModernBertMetadata(
        layout="hf",
        model_dir=mdir,
        config_or_manifest_sha256=cfg_sha,
        calibration_sha256=cal_sha,
        operating_point=operating_point,
        apply_d191_overrides=bool(apply_d191_overrides),
        model_version=model_version,
        role_classes=role_classes,
        marks=marks,
        temperatures=MappingProxyType(temps),
        role_accept_tau=role_tau,
        mark_thresholds=MappingProxyType(thresholds),
        applied_overrides=MappingProxyType(applied_overrides),
        max_section_tokens=max_tokens,
        cls_token_id=cls_id,
        sep_token_id=sep_id,
        pad_token_id=pad_id,
    )


class _TorchHfBackend:
    """Lazy-torch PyTorch bf16 + SDPA backend for ``hf-rhetorical-moves-v1``."""

    def __init__(
        self,
        metadata: ModernBertMetadata,
        *,
        device: str = "cuda",
        precision: str | None = None,
        compile_model: bool = False,
        compile_mode: str = "default",
        compile_buckets: Sequence[int] = DEFAULT_COMPILE_BUCKETS,
    ) -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
        resolved_precision = precision or ("bf16" if device == "cuda" else "fp32")
        if resolved_precision not in ("bf16", "fp32"):
            raise ValueError(f'precision must be "bf16" or "fp32", got {resolved_precision!r}')
        if device == "cpu" and resolved_precision != "fp32":
            raise ValueError('CPU execution supports precision="fp32" only')
        compile_flag, resolved_mode, validated_buckets = _validate_compile_options(
            compile_model, compile_mode, compile_buckets
        )

        # Enforce I9 offline execution before importing transformers.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"

        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

        self._torch = torch
        self.device = device
        self.precision = resolved_precision
        self._dtype = torch.bfloat16 if (device == "cuda" and resolved_precision == "bf16") else torch.float32
        self.compile_model = compile_flag
        self.compile_mode = resolved_mode
        self.compile_buckets = validated_buckets
        self.compiled = False
        self.compile_fallback_reason: str | None = None

        if device == "cuda":
            torch.cuda.init()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(metadata.model_dir),
            local_files_only=True,
            trust_remote_code=True,
        )
        model = AutoModel.from_pretrained(
            str(metadata.model_dir),
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        self._model = model.to(device=device, dtype=self._dtype).eval()
        self._eager_model = self._model
        self._compiled_model: Any | None = None
        if self.compile_model:
            if device == "cpu":
                self.compiled = False
                self.compile_fallback_reason = "cpu_eager_only"
            else:
                try:
                    self._compiled_model = torch.compile(
                        self._eager_model,
                        mode=self.compile_mode,
                        dynamic=False,
                    )
                    self.compiled = True
                except Exception as exc:
                    self._compiled_model = None
                    self.compiled = False
                    self.compile_fallback_reason = f"{type(exc).__name__}: {exc}"
        if device == "cuda":
            torch.cuda.synchronize()
        self.model_load_seconds = round(time.perf_counter() - t0, 4)

        self.cls_token_id = int(
            self._tokenizer.cls_token_id
            if self._tokenizer.cls_token_id is not None
            else metadata.cls_token_id
        )
        self.sep_token_id = int(
            self._tokenizer.sep_token_id
            if self._tokenizer.sep_token_id is not None
            else metadata.sep_token_id
        )
        self.pad_token_id = int(
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else metadata.pad_token_id
        )

    def encode_text(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def warmup(self, *, seq_len: int = 1024, span_count: int = 32) -> None:
        torch = self._torch
        seq_len = max(int(seq_len), int(span_count) * 2 + 2)
        span_count = max(1, int(span_count))
        ids = [self.cls_token_id] + [1000] * (seq_len - 1)
        step = (seq_len - 1) // span_count
        starts: list[int] = []
        ends: list[int] = []
        cur = 1
        for i in range(span_count):
            end = min(seq_len - 1, cur + max(1, step - 1)) if i < span_count - 1 else (seq_len - 1)
            if end <= cur:
                end = min(seq_len - 1, cur + 1)
            ids[end] = self.sep_token_id
            starts.append(cur)
            ends.append(end)
            cur = min(seq_len - 2, end + 1)
        self.forward_spans(ids, starts, ends)
        if self.device == "cuda":
            torch.cuda.synchronize()

    def forward_spans(
        self,
        input_ids: Sequence[int],
        span_starts: Sequence[int],
        span_ends: Sequence[int],
    ) -> tuple[list[list[float]], list[list[float]]]:
        torch = self._torch
        cast_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if (self.device == "cuda" and self.precision == "bf16")
            else contextlib.nullcontext()
        )
        if (
            self.compiled
            and self._compiled_model is not None
            and len(input_ids) <= self.compile_buckets[-1]
        ):
            padded_ids, attn_mask = pad_to_bucket(
                input_ids, self.pad_token_id, self.compile_buckets
            )
            orig_spans = len(span_starts)
            starts_list = list(span_starts)
            ends_list = list(span_ends)
            for sb in _SPAN_COMPILE_BUCKETS:
                if sb >= orig_spans:
                    pad_s = sb - orig_spans
                    if pad_s > 0:
                        starts_list.extend([-1] * pad_s)
                        ends_list.extend([-1] * pad_s)
                    break
            ids_t = torch.tensor([padded_ids], dtype=torch.long, device=self.device)
            mask_t = torch.tensor([attn_mask], dtype=torch.long, device=self.device)
            st_t = torch.tensor([starts_list], dtype=torch.long, device=self.device)
            en_t = torch.tensor([ends_list], dtype=torch.long, device=self.device)
            try:
                with torch.inference_mode(), cast_ctx:
                    out = self._compiled_model(
                        input_ids=ids_t,
                        attention_mask=mask_t,
                        span_starts=st_t,
                        span_ends=en_t,
                        return_dict=True,
                    )
                    role_logits = out.role_logits[0, :orig_spans].float().cpu().tolist()
                    mark_logits = out.mark_logits[0, :orig_spans].float().cpu().tolist()
                return role_logits, mark_logits
            except Exception as exc:
                self._compiled_model = None
                self.compiled = False
                self.compile_fallback_reason = f"{type(exc).__name__}: {exc}"

        ids_t = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
        mask_t = torch.ones_like(ids_t, dtype=torch.long)
        st_t = torch.tensor([list(span_starts)], dtype=torch.long, device=self.device)
        en_t = torch.tensor([list(span_ends)], dtype=torch.long, device=self.device)
        with torch.inference_mode(), cast_ctx:
            out = self._eager_model(
                input_ids=ids_t,
                attention_mask=mask_t,
                span_starts=st_t,
                span_ends=en_t,
                return_dict=True,
            )
            role_logits = out.role_logits[0].float().cpu().tolist()
            mark_logits = out.mark_logits[0].float().cpu().tolist()
        return role_logits, mark_logits


class _TorchLegacyBundleBackend:
    """Lazy-torch backend for backward-compatible ``mv135-production-bundle/1`` layout."""

    def __init__(
        self,
        metadata: ModernBertMetadata,
        *,
        device: str = "cuda",
        precision: str | None = None,
    ) -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
        resolved_precision = precision or ("bf16" if device == "cuda" else "fp32")
        if resolved_precision not in ("bf16", "fp32"):
            raise ValueError(f'precision must be "bf16" or "fp32", got {resolved_precision!r}')
        if device == "cpu" and resolved_precision != "fp32":
            raise ValueError('CPU execution supports precision="fp32" only')

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"

        import tokenizers
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

        self._torch = torch
        self.device = device
        self.precision = resolved_precision
        self._use_bf16 = device == "cuda" and resolved_precision == "bf16"
        self._marks = metadata.marks

        bdir = metadata.model_dir
        bmeta = load_bundle_metadata(bdir, apply_d191_overrides=False)
        weights_path = bdir / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"missing model.safetensors in {bdir}")

        if device == "cuda":
            torch.cuda.init()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        config = AutoConfig.from_pretrained(bdir, local_files_only=True)
        attention = str(bmeta.encoder.get("attention", "sdpa"))
        encoder = AutoModel.from_config(config, dtype=torch.float32, attn_implementation=attention)
        head_classes: dict[str, int] = {
            "role": len(metadata.role_classes),
            **{m: 2 for m in metadata.marks},
        }

        class _MultiHeadTagger(torch.nn.Module):
            def __init__(self, enc: Any, dropout: float) -> None:
                super().__init__()
                self.encoder = enc
                self.drop = torch.nn.Dropout(dropout)
                self.heads = torch.nn.ModuleDict(
                    {
                        h: torch.nn.Linear(enc.config.hidden_size, n_cls)
                        for h, n_cls in head_classes.items()
                    }
                )

            def forward(self, ids: Any, sep_positions: Any, use_bf16: bool) -> dict[str, Any]:
                cast = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with cast:
                    states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
                pooled = self.drop(states[sep_positions].float())
                return {h: layer(pooled) for h, layer in self.heads.items()}

        net = _MultiHeadTagger(encoder, bmeta.dropout)
        state = load_file(str(weights_path), device="cpu")
        net.load_state_dict(state, strict=True)
        del state
        self._net = net.to(device).eval()
        self._tok = tokenizers.Tokenizer.from_file(str(bdir / "tokenizer.json"))
        self.cls_token_id = int(getattr(config, "cls_token_id", metadata.cls_token_id))
        self.sep_token_id = int(getattr(config, "sep_token_id", metadata.sep_token_id))
        self.pad_token_id = int(getattr(config, "pad_token_id", metadata.pad_token_id))

        if device == "cuda":
            torch.cuda.synchronize()
        self.model_load_seconds = round(time.perf_counter() - t0, 4)

    def encode_text(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def warmup(self, *, seq_len: int = 1024, span_count: int = 32) -> None:
        torch = self._torch
        seq_len = max(int(seq_len), int(span_count) * 2 + 2)
        span_count = max(1, int(span_count))
        ids = [self.cls_token_id] + [1000] * (seq_len - 1)
        step = (seq_len - 1) // span_count
        starts: list[int] = []
        ends: list[int] = []
        cur = 1
        for i in range(span_count):
            end = min(seq_len - 1, cur + max(1, step - 1)) if i < span_count - 1 else (seq_len - 1)
            ids[end] = self.sep_token_id
            starts.append(cur)
            ends.append(end)
            cur = min(seq_len - 2, end + 1)
        self.forward_spans(ids, starts, ends)
        if self.device == "cuda":
            torch.cuda.synchronize()

    def forward_spans(
        self,
        input_ids: Sequence[int],
        span_starts: Sequence[int],
        span_ends: Sequence[int],
    ) -> tuple[list[list[float]], list[list[float]]]:
        del span_starts
        torch = self._torch
        ids_t = torch.tensor(list(input_ids), dtype=torch.long, device=self.device)
        marks_t = torch.tensor(list(span_ends), dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out_map = self._net(ids_t, marks_t, self._use_bf16)
            role_logits = out_map["role"].detach().float().cpu().tolist()
            # Convert 2-class [no, yes] mark logits to scalar (yes - no) logits.
            mark_cols: list[list[float]] = []
            for m in self._marks:
                m_vals = out_map[m].detach().float().cpu().tolist()
                mark_cols.append([float(row[1] - row[0]) for row in m_vals])
            n_spans = len(role_logits)
            mark_logits = [
                [mark_cols[m_i][s_i] for m_i in range(len(self._marks))]
                for s_i in range(n_spans)
            ]
        return role_logits, mark_logits


def _group_nodes_by_paragraph(
    nodes: Sequence[SectionNode],
) -> list[list[tuple[int, SectionNode]]]:
    """Group section nodes into contiguous paragraphs while preserving reading order."""
    paragraphs: list[list[tuple[int, SectionNode]]] = []
    cur_pid: str | None = None
    cur_group: list[tuple[int, SectionNode]] = []
    for idx, node in enumerate(nodes):
        pid = node.paragraph_id if node.paragraph_id is not None else f"__solo_{idx}"
        if cur_group and pid != cur_pid:
            paragraphs.append(cur_group)
            cur_group = []
        cur_pid = pid
        cur_group.append((idx, node))
    if cur_group:
        paragraphs.append(cur_group)
    return paragraphs


def _build_prefix(
    encode_fn: Callable[[str], list[int]],
    cls_id: int,
    sep_id: int,
    section_heading: str,
    max_tokens: int,
) -> list[int]:
    prefix = [cls_id]
    if section_heading and section_heading.strip():
        h_ids = encode_fn(f"Heading: {section_heading.strip()}")
        prefix.extend(h_ids[: max(1, max_tokens // 4)])
        prefix.append(sep_id)
    return prefix


def _pack_paragraphs_into_chunks(
    encoded_paras: Sequence[Sequence[tuple[int, SectionNode, list[int]]]],
    *,
    prefix: Sequence[int],
    sep_id: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Pack paragraphs identically to ``modeling_rhetorical_moves._build_chunks``."""
    chunks: list[dict[str, Any]] = []

    def _new() -> dict[str, Any]:
        return {
            "input_ids": list(prefix),
            "span_starts": [],
            "span_ends": [],
            "node_indices": [],
            "_para_count": 0,
        }

    def _finish(ch: dict[str, Any]) -> dict[str, Any]:
        return {
            "input_ids": ch["input_ids"],
            "span_starts": ch["span_starts"],
            "span_ends": ch["span_ends"],
            "node_indices": ch["node_indices"],
        }

    cur = _new()
    for entries in encoded_paras:
        if not entries:
            continue
        cost = (1 if cur["_para_count"] > 0 else 0) + sum(len(ids) + 1 for _, _, ids in entries)
        if cur["span_starts"] and len(cur["input_ids"]) + cost > max_tokens:
            chunks.append(_finish(cur))
            cur = _new()

        single_cost = sum(len(ids) + 1 for _, _, ids in entries)
        if len(prefix) + single_cost <= max_tokens:
            if cur["_para_count"] > 0:
                cur["input_ids"].append(sep_id)
            for node_idx, _, ids in entries:
                start = len(cur["input_ids"])
                cur["input_ids"].extend(ids)
                end = len(cur["input_ids"])
                cur["input_ids"].append(sep_id)
                cur["span_starts"].append(start)
                cur["span_ends"].append(end)
                cur["node_indices"].append(node_idx)
            cur["_para_count"] += 1
        else:
            if cur["_para_count"] > 0:
                chunks.append(_finish(cur))
                cur = _new()
            for node_idx, _, ids in entries:
                budget = max(1, max_tokens - len(prefix) - 1)
                clipped = ids[:budget]
                if cur["span_starts"] and len(cur["input_ids"]) + len(clipped) + 1 > max_tokens:
                    chunks.append(_finish(cur))
                    cur = _new()
                start = len(cur["input_ids"])
                cur["input_ids"].extend(clipped)
                end = len(cur["input_ids"])
                cur["input_ids"].append(sep_id)
                cur["span_starts"].append(start)
                cur["span_ends"].append(end)
                cur["node_indices"].append(node_idx)
                cur["_para_count"] = 1

    if cur["span_starts"]:
        chunks.append(_finish(cur))
    return chunks


def _build_live_window_chunk(
    encoded_paras: Sequence[Sequence[tuple[int, SectionNode, list[int]]]],
    dirty_para_indices: Sequence[int],
    *,
    prefix: Sequence[int],
    sep_id: int,
    max_live_tokens: int,
    dirty_node_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Pack whole paragraphs centered around ``dirty_para_indices`` within ``max_live_tokens``."""
    n_paras = len(encoded_paras)
    para_costs = [sum(len(ids) + 1 for _, _, ids in entries) for entries in encoded_paras]
    if not dirty_para_indices:
        anchor_lo = 0
        anchor_hi = 0
    else:
        anchor_lo = max(0, min(dirty_para_indices))
        anchor_hi = min(n_paras - 1, max(dirty_para_indices))

    selected: set[int] = set()
    used_tokens = len(prefix)

    def _cost_to_add(p_idx: int) -> int:
        return (1 if selected else 0) + para_costs[p_idx]

    # 1. Include dirty paragraphs first (preferring dirty indices directly).
    dirty_set = sorted(set(p for p in dirty_para_indices if 0 <= p < n_paras))
    for p_idx in dirty_set:
        c = _cost_to_add(p_idx)
        if used_tokens + c <= max_live_tokens:
            selected.add(p_idx)
            used_tokens += c

    # 2. Fill any interior paragraphs between anchor_lo and anchor_hi if they fit.
    for p_idx in range(anchor_lo, anchor_hi + 1):
        if p_idx in selected:
            continue
        c = _cost_to_add(p_idx)
        if used_tokens + c <= max_live_tokens:
            selected.add(p_idx)
            used_tokens += c

    # 3. Expand outward contiguously alternating left and right around [anchor_lo, anchor_hi].
    # Stop expanding a side as soon as its immediate adjacent paragraph exceeds the budget so
    # we never skip an adjacent paragraph to pull in a smaller non-adjacent one further out.
    left = anchor_lo - 1
    right = anchor_hi + 1
    can_left = left >= 0
    can_right = right < n_paras
    while can_left or can_right:
        if can_left:
            c = _cost_to_add(left)
            if used_tokens + c <= max_live_tokens:
                selected.add(left)
                used_tokens += c
                left -= 1
                can_left = left >= 0
            else:
                can_left = False
        if can_right:
            c = _cost_to_add(right)
            if used_tokens + c <= max_live_tokens:
                selected.add(right)
                used_tokens += c
                right += 1
                can_right = right < n_paras
            else:
                can_right = False

    # Build the single live window chunk in reading order.
    input_ids = list(prefix)
    span_starts: list[int] = []
    span_ends: list[int] = []
    node_indices: list[int] = []

    if selected:
        for p_count, p_idx in enumerate(sorted(selected)):
            if p_count > 0:
                input_ids.append(sep_id)
            for node_idx, _, ids in encoded_paras[p_idx]:
                start = len(input_ids)
                input_ids.extend(ids)
                end = len(input_ids)
                input_ids.append(sep_id)
                span_starts.append(start)
                span_ends.append(end)
                node_indices.append(node_idx)
    else:
        # Fallback when even a single dirty paragraph exceeds max_live_tokens:
        # center a contiguous sentence window around the dirty sentence(s) in the
        # primary dirty paragraph rather than always starting from sentence 0.
        primary = dirty_set[0] if dirty_set else 0
        primary_entries = encoded_paras[primary]
        n_sents = len(primary_entries)
        dirty_ids_set = dirty_node_ids or set()
        dirty_sent_indices = [
            s_i for s_i, (_, node, _) in enumerate(primary_entries) if node.node_id in dirty_ids_set
        ]
        if dirty_sent_indices:
            s_lo = min(dirty_sent_indices)
            s_hi = max(dirty_sent_indices)
        else:
            s_lo = 0
            s_hi = 0

        sent_costs = [len(ids) + 1 for _, _, ids in primary_entries]
        selected_sents: set[int] = set()
        sent_used = len(prefix)

        for s_i in dirty_sent_indices:
            if sent_used + sent_costs[s_i] <= max_live_tokens:
                selected_sents.add(s_i)
                sent_used += sent_costs[s_i]

        for s_i in range(s_lo, s_hi + 1):
            if s_i in selected_sents:
                continue
            if sent_used + sent_costs[s_i] <= max_live_tokens:
                selected_sents.add(s_i)
                sent_used += sent_costs[s_i]

        s_left = s_lo - 1
        s_right = s_hi + 1
        can_s_left = s_left >= 0
        can_s_right = s_right < n_sents
        while can_s_left or can_s_right:
            if can_s_left:
                if sent_used + sent_costs[s_left] <= max_live_tokens:
                    selected_sents.add(s_left)
                    sent_used += sent_costs[s_left]
                    s_left -= 1
                    can_s_left = s_left >= 0
                else:
                    can_s_left = False
            if can_s_right:
                if sent_used + sent_costs[s_right] <= max_live_tokens:
                    selected_sents.add(s_right)
                    sent_used += sent_costs[s_right]
                    s_right += 1
                    can_s_right = s_right < n_sents
                else:
                    can_s_right = False

        if selected_sents:
            for s_i in sorted(selected_sents):
                node_idx, _, ids = primary_entries[s_i]
                start = len(input_ids)
                input_ids.extend(ids)
                end = len(input_ids)
                input_ids.append(sep_id)
                span_starts.append(start)
                span_ends.append(end)
                node_indices.append(node_idx)
        elif primary_entries:
            # Even the primary dirty sentence itself exceeds the remaining token budget:
            # clip it so it is still scored within max_live_tokens.
            node_idx, _, ids = primary_entries[s_lo]
            remaining = max_live_tokens - len(input_ids) - 1
            if remaining > 0:
                clipped = ids[:remaining]
                start = len(input_ids)
                input_ids.extend(clipped)
                end = len(input_ids)
                input_ids.append(sep_id)
                span_starts.append(start)
                span_ends.append(end)
                node_indices.append(node_idx)

    return {
        "input_ids": input_ids,
        "span_starts": span_starts,
        "span_ends": span_ends,
        "node_indices": node_indices,
    }


@dataclass(frozen=True)
class _CachedSection:
    predictions: dict[str, BundlePrediction]
    is_full: bool


@dataclass(frozen=True)
class _SectionSnapshot:
    node_hashes: Mapping[str, str]
    predictions: Mapping[str, BundlePrediction]


class ModernBertFastPathScorer:
    """Persistent GPU fast-path scorer for ``ModernBertForRhetoricalMoves`` with LRU cache."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
        *,
        device: str = "cuda",
        precision: str | None = None,
        operating_point: str = "strict_5pct",
        apply_d191_overrides: bool = True,
        max_sections: int = 512,
        max_live_tokens: int = 1024,
        max_section_tokens: int | None = None,
        warmup_passes: int = 2,
        warmup_seq_len: int = 1024,
        warmup_span_count: int = 32,
        compile_model: bool = False,
        compile_mode: str = "default",
        compile_buckets: Sequence[int] = DEFAULT_COMPILE_BUCKETS,
        backend: ModernBertBackend | None = None,
        lock: threading.Lock | None = None,
    ) -> None:
        _check_positive_int(max_sections, "max_sections")
        _check_positive_int(max_live_tokens, "max_live_tokens")
        _check_non_negative_int(warmup_passes, "warmup_passes")
        compile_flag, resolved_mode, validated_buckets = _validate_compile_options(
            compile_model, compile_mode, compile_buckets
        )

        self.metadata = load_modernbert_metadata(
            model_dir,
            operating_point=operating_point,
            apply_d191_overrides=apply_d191_overrides,
        )
        self.max_sections = max_sections
        self.max_live_tokens = max_live_tokens
        self.max_section_tokens = (
            _check_positive_int(max_section_tokens, "max_section_tokens")
            if max_section_tokens is not None
            else self.metadata.max_section_tokens
        )
        self.compile_model = compile_flag
        self.compile_mode = resolved_mode
        self.compile_buckets = validated_buckets
        self.compile_warmup_seconds: float = 0.0

        if backend is not None:
            self._backend: ModernBertBackend = backend
        elif self.metadata.layout == "hf":
            self._backend = _TorchHfBackend(
                self.metadata,
                device=device,
                precision=precision,
                compile_model=compile_flag,
                compile_mode=resolved_mode,
                compile_buckets=validated_buckets,
            )
        else:
            self._backend = _TorchLegacyBundleBackend(self.metadata, device=device, precision=precision)

        self._lock = lock if lock is not None else threading.Lock()
        self._section_cache: OrderedDict[tuple[str, str], _CachedSection] = OrderedDict()
        self._section_snapshots: OrderedDict[tuple[str, str], _SectionSnapshot] = OrderedDict()
        self._token_cache: OrderedDict[str, list[int]] = OrderedDict()
        self._max_token_cache_entries = 16_384

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._forward_calls = 0
        self._windowed_calls = 0

        if warmup_passes > 0:
            with self._lock:
                if self.compiled:
                    warm_buckets = [b for b in self.compile_buckets if b <= self.max_live_tokens]
                    if not warm_buckets:
                        warm_buckets = [warmup_seq_len]
                    t_warm_0 = time.perf_counter()
                    for _ in range(warmup_passes):
                        for b in warm_buckets:
                            span_n = min(warmup_span_count, max(1, (b - 2) // 2))
                            self._backend.warmup(seq_len=b, span_count=span_n)
                    self.compile_warmup_seconds = round(time.perf_counter() - t_warm_0, 4)
                else:
                    for _ in range(warmup_passes):
                        self._backend.warmup(seq_len=warmup_seq_len, span_count=warmup_span_count)

    @property
    def model_version(self) -> str:
        return self.metadata.model_version

    @property
    def role_accept_tau(self) -> float:
        return self.metadata.role_accept_tau

    @property
    def mark_thresholds(self) -> Mapping[str, float]:
        return self.metadata.mark_thresholds

    @property
    def operating_point(self) -> str:
        return self.metadata.operating_point

    @property
    def apply_d191_overrides(self) -> bool:
        return self.metadata.apply_d191_overrides

    @property
    def device(self) -> str:
        return self._backend.device

    @property
    def precision(self) -> str:
        return self._backend.precision

    @property
    def model_load_seconds(self) -> float:
        return self._backend.model_load_seconds

    @property
    def compiled(self) -> bool:
        return bool(getattr(self._backend, "compiled", False))

    @property
    def compile_fallback_reason(self) -> str | None:
        reason = getattr(self._backend, "compile_fallback_reason", None)
        return str(reason) if reason is not None else None

    def stats(self) -> dict[str, Any]:
        """Return cache counters plus bucketed ``torch.compile`` status metadata."""
        cs = self.cache_stats()
        return {
            "hits": cs.hits,
            "misses": cs.misses,
            "evictions": cs.evictions,
            "size": cs.size,
            "max_sections": cs.max_sections,
            "forward_calls": cs.forward_calls,
            "windowed_calls": cs.windowed_calls,
            "compile_model": self.compile_model,
            "compiled": self.compiled,
            "compile_mode": self.compile_mode,
            "compile_buckets": self.compile_buckets,
            "compile_warmup_seconds": self.compile_warmup_seconds,
            "compile_fallback_reason": self.compile_fallback_reason,
        }

    def cache_stats(self) -> SectionCacheStats:
        with self._lock:
            return SectionCacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=len(self._section_cache),
                max_sections=self.max_sections,
                forward_calls=self._forward_calls,
                windowed_calls=self._windowed_calls,
            )

    def clear_cache(self) -> None:
        with self._lock:
            self._section_cache.clear()
            self._section_snapshots.clear()
            self._token_cache.clear()

    def _encode_node_cached(self, node: SectionNode) -> list[int]:
        key = node.resolved_hash()
        cached = self._token_cache.get(key)
        if cached is not None:
            self._token_cache.move_to_end(key)
            return cached
        ids = self._backend.encode_text(node.text)
        self._token_cache[key] = ids
        while len(self._token_cache) > self._max_token_cache_entries:
            self._token_cache.popitem(last=False)
        return ids

    def _calibrate_span_outputs(
        self,
        node_ids: Sequence[str],
        role_logits: Sequence[Sequence[float]],
        mark_logits: Sequence[Sequence[float]],
    ) -> dict[str, BundlePrediction]:
        role_temp = self.metadata.temperatures["role"]
        role_tau = self.metadata.role_accept_tau
        role_classes = self.metadata.role_classes
        marks = self.metadata.marks
        temps = self.metadata.temperatures
        thresholds = self.metadata.mark_thresholds

        preds: dict[str, BundlePrediction] = {}
        for node_id, r_row, m_row in zip(node_ids, role_logits, mark_logits, strict=True):
            probs, best_idx, conf, accepted = calibrate_role_logits(
                r_row,
                temperature=role_temp,
                tau=role_tau,
            )
            role_probs = MappingProxyType(
                {cls: float(probs[c_i]) for c_i, cls in enumerate(role_classes)}
            )
            row_marks = {m: float(m_row[m_i]) for m_i, m in enumerate(marks)}
            calibrated_marks = apply_mark_thresholds(
                row_marks,
                temperatures=temps,
                thresholds=thresholds,
                is_logits=True,
            )
            marks_out = MappingProxyType({m: MappingProxyType(v) for m, v in calibrated_marks.items()})
            preds[node_id] = BundlePrediction(
                node_id=node_id,
                role_label=role_classes[best_idx],
                role_confidence=conf,
                role_accepted=accepted,
                role_probs=role_probs,
                marks=marks_out,
            )
        return preds

    def _store_in_cache(
        self,
        cache_key: tuple[str, str],
        snap_key: tuple[str, str],
        nodes: Sequence[SectionNode],
        preds: dict[str, BundlePrediction],
        *,
        is_full: bool,
    ) -> None:
        entry = _CachedSection(predictions=preds, is_full=is_full)
        if cache_key in self._section_cache:
            self._section_cache.move_to_end(cache_key)
            self._section_cache[cache_key] = entry
        else:
            self._section_cache[cache_key] = entry
            while len(self._section_cache) > self.max_sections:
                self._section_cache.popitem(last=False)
                self._evictions += 1

        snapshot = _SectionSnapshot(
            node_hashes={n.node_id: n.resolved_hash() for n in nodes},
            predictions=dict(preds),
        )
        if snap_key in self._section_snapshots:
            self._section_snapshots.move_to_end(snap_key)
            self._section_snapshots[snap_key] = snapshot
        else:
            self._section_snapshots[snap_key] = snapshot
            while len(self._section_snapshots) > self.max_sections:
                self._section_snapshots.popitem(last=False)

    def score_section(
        self,
        section_id: str,
        nodes: Sequence[SectionNode],
        *,
        section_heading: str = "",
        dirty_node_ids: Iterable[str] | None = None,
        live: bool = True,
    ) -> dict[str, BundlePrediction]:
        """Score a section, hitting the dirty-section LRU cache or running a windowed/full forward pass."""
        node_tuple = tuple(nodes)
        if not node_tuple:
            return {}

        sec_hash = compute_section_hash(section_id, section_heading, node_tuple)
        cache_key = (sec_hash, self.model_version)
        snap_key = (section_id, self.model_version)

        with self._lock:
            cached = self._section_cache.get(cache_key)
            if cached is not None and (live or cached.is_full):
                self._section_cache.move_to_end(cache_key)
                self._hits += 1
                return dict(cached.predictions)

            self._misses += 1
            prev_snap = self._section_snapshots.get(snap_key)

            # Group nodes into paragraphs and tokenize each sentence (cached by content_hash).
            grouped = _group_nodes_by_paragraph(node_tuple)
            encoded_paras: list[list[tuple[int, SectionNode, list[int]]]] = []
            for para in grouped:
                enc_para = [
                    (idx, node, self._encode_node_cached(node))
                    for idx, node in para
                ]
                encoded_paras.append(enc_para)

            token_budget = self.max_live_tokens if live else self.max_section_tokens
            prefix = _build_prefix(
                self._backend.encode_text,
                self._backend.cls_token_id,
                self._backend.sep_token_id,
                section_heading,
                token_budget,
            )

            total_section_tokens = (
                len(prefix)
                + max(0, len(encoded_paras) - 1)
                + sum(len(ids) + 1 for para in encoded_paras for _, _, ids in para)
            )

            use_live_window = live and total_section_tokens > self.max_live_tokens
            if use_live_window:
                dirty_ids = set(dirty_node_ids) if dirty_node_ids is not None else set()
                if not dirty_ids and prev_snap is not None:
                    for n in node_tuple:
                        if prev_snap.node_hashes.get(n.node_id) != n.resolved_hash():
                            dirty_ids.add(n.node_id)

                dirty_para_indices = [
                    p_i
                    for p_i, para in enumerate(encoded_paras)
                    if any(n.node_id in dirty_ids for _, n, _ in para)
                ]
                chunks = [
                    _build_live_window_chunk(
                        encoded_paras,
                        dirty_para_indices,
                        prefix=prefix,
                        sep_id=self._backend.sep_token_id,
                        max_live_tokens=self.max_live_tokens,
                        dirty_node_ids=dirty_ids,
                    )
                ]
                self._windowed_calls += 1
            else:
                chunks = _pack_paragraphs_into_chunks(
                    encoded_paras,
                    prefix=prefix,
                    sep_id=self._backend.sep_token_id,
                    max_tokens=self.max_section_tokens,
                )

            merged_preds: dict[str, BundlePrediction] = {}
            if use_live_window and prev_snap is not None:
                # Retain cached predictions for untouched nodes outside the live window.
                for n in node_tuple:
                    if prev_snap.node_hashes.get(n.node_id) == n.resolved_hash():
                        old_pred = prev_snap.predictions.get(n.node_id)
                        if old_pred is not None:
                            merged_preds[n.node_id] = old_pred

            for ch in chunks:
                if not ch["span_starts"]:
                    continue
                role_logits, mark_logits = self._backend.forward_spans(
                    ch["input_ids"],
                    ch["span_starts"],
                    ch["span_ends"],
                )
                self._forward_calls += 1
                chunk_node_ids = [node_tuple[idx].node_id for idx in ch["node_indices"]]
                chunk_preds = self._calibrate_span_outputs(chunk_node_ids, role_logits, mark_logits)
                merged_preds.update(chunk_preds)

            self._store_in_cache(
                cache_key,
                snap_key,
                node_tuple,
                merged_preds,
                is_full=not use_live_window,
            )
            return dict(merged_preds)

    def make_classify_fn(
        self,
        *,
        section_provider: Callable[[str], tuple[str, Sequence[SectionNode]]] | None = None,
        method_ref: str | None = None,
        clock: Callable[[], str] | None = None,
        live: bool = True,
    ) -> Callable[[tuple[DirtyNode, ...], Any], tuple[Signal, ...]]:
        """Return a ``FastPath``-compatible ``classify_fn(nodes, embeddings) -> tuple[Signal, ...]``."""
        resolved_method_ref = method_ref or f"modernbert-hf:{self.model_version}"
        time_fn = _utc_now_iso if clock is None else clock

        def classify_fn(nodes: tuple[DirtyNode, ...], embeddings: Any) -> tuple[Signal, ...]:
            del embeddings
            node_tuple = tuple(nodes)
            if not node_tuple:
                return ()

            dirty_by_sec: dict[str, list[DirtyNode]] = {}
            for dn in node_tuple:
                sec_id = dn.section_id or "__default__"
                dirty_by_sec.setdefault(sec_id, []).append(dn)

            preds_by_id: dict[str, BundlePrediction] = {}
            for sec_id, sec_dirty in dirty_by_sec.items():
                dirty_ids = {dn.node_id for dn in sec_dirty}
                if section_provider is not None:
                    heading, sec_nodes = section_provider(sec_id)
                else:
                    heading = ""
                    sec_nodes = tuple(
                        SectionNode(
                            node_id=dn.node_id,
                            text=dn.text,
                            content_hash=dn.resolved_hash(),
                            level=dn.level,
                        )
                        for dn in sec_dirty
                    )
                sec_preds = self.score_section(
                    sec_id,
                    sec_nodes,
                    section_heading=heading,
                    dirty_node_ids=dirty_ids,
                    live=live,
                )
                preds_by_id.update(sec_preds)

            computed_at = time_fn()
            signals: list[Signal] = []
            for dn in node_tuple:
                pred = preds_by_id.get(dn.node_id)
                if pred is None:
                    continue
                signals.append(
                    Signal(
                        node_id=dn.node_id,
                        level=dn.level,
                        kind="move",
                        value=pred.role_label,
                        confidence=pred.role_confidence,
                        method_ref=resolved_method_ref,
                        layer="provisional",
                        computed_at=computed_at,
                    )
                )
            return tuple(signals)

        return classify_fn


class CachedEmbedder:
    """Bounded ``(content_hash, model_id)`` LRU cache wrapping any batch or sentence embedder."""

    def __init__(
        self,
        embedder: Any,
        *,
        model_id: str,
        max_entries: int = 16_384,
        lock: threading.Lock | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        _check_positive_int(max_entries, "max_entries")
        self._embedder = embedder
        self.model_id = model_id
        self.max_entries = max_entries
        self._lock = lock if lock is not None else threading.Lock()
        self._cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._embed_calls = 0
        self._evictions = 0

        if hasattr(embedder, "embed_texts") and callable(embedder.embed_texts):
            self._batch_fn: Callable[[list[str]], Sequence[Any]] = embedder.embed_texts
        elif callable(embedder):
            self._batch_fn = embedder
        elif hasattr(embedder, "embed_sentence") and callable(embedder.embed_sentence):
            self._batch_fn = lambda texts: [embedder.embed_sentence(t) for t in texts]
        else:
            raise TypeError(
                "embedder must be callable(list[str]) or expose embed_texts / embed_sentence"
            )

    @property
    def dims(self) -> int:
        return int(getattr(self._embedder, "dims"))

    @property
    def model_load_seconds(self) -> float:
        return float(getattr(self._embedder, "model_load_seconds", 0.0))

    def sync(self) -> None:
        fn = getattr(self._embedder, "sync", None)
        if callable(fn):
            fn()

    def reset_peak_vram(self) -> None:
        fn = getattr(self._embedder, "reset_peak_vram", None)
        if callable(fn):
            fn()

    def peak_vram_mb(self) -> float | None:
        fn = getattr(self._embedder, "peak_vram_mb", None)
        return fn() if callable(fn) else None

    def hardware_info(self) -> dict[str, Any]:
        fn = getattr(self._embedder, "hardware_info", None)
        return fn() if callable(fn) else {}

    def stats(self) -> EmbedCacheStats:
        with self._lock:
            return EmbedCacheStats(
                hits=self._hits,
                misses=self._misses,
                embed_calls=self._embed_calls,
                evictions=self._evictions,
                size=len(self._cache),
                max_entries=self.max_entries,
            )

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        content_hashes: Sequence[str | None] | None = None,
    ) -> list[Any]:
        """Return embeddings for ``texts``, encoding only cache-miss items in a single batch call."""
        text_list = list(texts)
        if not text_list:
            return []
        if content_hashes is not None and len(content_hashes) != len(text_list):
            raise ValueError("content_hashes length must match texts length")

        keys: list[tuple[str, str]] = []
        for idx, text in enumerate(text_list):
            h = (
                content_hashes[idx]
                if (content_hashes is not None and content_hashes[idx] is not None)
                else node_hash(text)
            )
            keys.append((str(h), self.model_id))

        with self._lock:
            results: list[Any] = [None] * len(text_list)
            miss_keys: list[tuple[str, str]] = []
            miss_texts: list[str] = []
            seen_miss: dict[tuple[str, str], int] = {}
            miss_slots: list[tuple[int, tuple[str, str]]] = []

            for idx, (key, text) in enumerate(zip(keys, text_list, strict=True)):
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    results[idx] = cached
                    self._hits += 1
                elif key in seen_miss:
                    # Deduplicate identical miss within the same batch call.
                    self._hits += 1
                    miss_slots.append((idx, key))
                else:
                    self._misses += 1
                    seen_miss[key] = len(miss_texts)
                    miss_keys.append(key)
                    miss_texts.append(text)
                    miss_slots.append((idx, key))

            if miss_texts:
                computed = list(self._batch_fn(miss_texts))
                self._embed_calls += 1
                if len(computed) != len(miss_texts):
                    raise ValueError(
                        f"underlying embedder returned {len(computed)} vectors for {len(miss_texts)} texts"
                    )
                key_to_vec = dict(zip(miss_keys, computed, strict=True))
                for key, vec in zip(miss_keys, computed, strict=True):
                    self._cache[key] = vec
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.max_entries:
                        self._cache.popitem(last=False)
                        self._evictions += 1
                for idx, key in miss_slots:
                    results[idx] = key_to_vec[key]

            return results

    def embed_sentence(self, text: str, *, content_hash: str | None = None) -> Any:
        hashes = [content_hash] if content_hash is not None else None
        return self.embed_texts([text], content_hashes=hashes)[0]
