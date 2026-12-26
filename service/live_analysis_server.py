"""LY-01 live offline loopback analysis server (BGE-M3 + PT-05 ONNX + D-194 RD-01).

Wires ``service.analysis_handler.create_analysis_service`` with:
- ``BAAI/bge-m3`` sentence embeddings (lazy-imported ``torch``/``transformers``,
  ``local_files_only=True``, ``bf16`` on CUDA / ``float32`` on CPU, CLS+L2 pooling
  matching ``analysis.live_distill._embed_bge_m3_cuda``),
- ``analysis.onnx_export.OnnxClassifier`` (``CPUExecutionProvider``,
  ``intra_op_num_threads=1``) serving distilled ONNX move heads, and
- ``analysis.redundancy.redundant_pairs`` (RD-01 / D-194 objective paired repetition
  surfacing without judging intentionality vs redundancy).

Production caller of ``service.analysis_handler.create_analysis_service``,
``analysis.onnx_export.OnnxClassifier``, and ``analysis.redundancy.redundant_pairs``;
consumable by ``editor/demo/server.js --analysis-url ...`` over loopback HTTP.

Invariants upheld:
- I2: sentence-level embeddings only.
- I4: every emitted ``Signal`` carries finite ``confidence`` in ``[0, 1]``, non-empty
  ``method_ref``, and ``layer="provisional"``.
- I6: preserves ``enforce_gates=True`` default (``redundancy`` live via passed G-04;
  ``move`` gated off while G-01 is pending).
- I8: zero aggregate quality, coherence, or evaluation words in payloads.
- I9: strictly offline (``local_files_only=True``, loopback ``127.0.0.1`` only, zero
  top-level ``torch``/``transformers`` imports so Gate Python imports cleanly).

Scale: per-request batch memory is bounded by ``max_batch``; BGE-M3 encodes in fixed
``batch_size`` chunks; RD-01 operates per request batch only.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import contextlib
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np

from analysis.cross_section_consistency import (
    SectionSentence,
    check_cross_section_consistency,
)
from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.fast_path import DirtyNode
from analysis.fluff_pacing import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_ENTAILMENT_THRESHOLD,
    DEFAULT_HIGH_QUANTILE,
    DEFAULT_LOW_QUANTILE,
    DEFAULT_MAX_CONCRETE_DENSITY,
    FLUFF_METHOD_REF,
    PACING_METHOD_REF,
    PacingEnvelope,
    SectionProfile,
    SentenceInfo,
    assess_section_pacing,
    count_concrete_entities,
    detect_fluff,
    fluff_candidates_to_signals,
    pacing_hints_to_signals,
)
from analysis.live_context_ablation import normalize_section_type
from analysis.onnx_export import OnnxClassifier, validate_sentence_batch
from analysis.redundancy import Unit, redundant_pairs
from analysis.signal_gates import DEFAULT_RESULTS_DIR, SignalFlag
from analysis.signals import BANNED_WORDS, Signal, lint_non_directive_label
from analysis.source_coverage import (
    DraftUnit,
    OBSERVATION_PARTIAL,
    OBSERVATION_UNADDRESSED,
    SourceFact,
    check_source_coverage,
)
from analysis.visibility import VisibilityPolicy
from service.analysis_handler import TwoLayerAnalysisHandler, create_analysis_service
from service.contract import node_hash
from service.network_guard import NetworkGuardError
from service.server import AnalysisService
from service.vectors import Level, LevelVector

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_REDUNDANCY_METHOD_REF = "rd01-d194-cosine"
DEFAULT_MARKS_METHOD_REF = "ds03-live-marks-onnx-r313"
TARGET_WARM_LATENCY_MS = 100.0

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "corpus",
    "private",
    "test_half",
    "mv33",
    "mv-33",
    "annotations",
    "edit_log",
    ".env",
)

_SECTION_DELIMITERS: tuple[str, ...] = ("::", "__", "/", ":")

# Newly invented synthetic multi-section technical sentences for loopback benchmarking.
# Contains 1 intentional cross-section repeated sentence pair (sec1::s0 <-> sec3::s1)
# and 7 distinct non-repeated sentences across 3 sections; zero private or corpus text.
_SYNTHETIC_REPEAT_SENTENCE = (
    "Steady-state calibration drift remained below two millivolts across all four thermal cycles."
)
SYNTHETIC_BENCH_ITEMS: tuple[tuple[str, str], ...] = (
    ("sec1::s0", _SYNTHETIC_REPEAT_SENTENCE),
    ("sec1::s1", "Optical interferometers recorded axial displacement at ten kilohertz without aliasing."),
    ("sec1::s2", "Each titanium fixture was annealed for six hours prior to baseline mounting."),
    ("sec2::s0", "Acoustic damping pads isolated floor vibrations below forty hertz during acquisition."),
    ("sec2::s1", "Differential pressure gauges sampled the manifold every fifty milliseconds."),
    ("sec2::s2", "Flow velocity profiles flattened once the upstream diffuser mesh was installed."),
    ("sec3::s0", "Power dissipation scaled quadratically with coil current across the test envelope."),
    ("sec3::s1", _SYNTHETIC_REPEAT_SENTENCE),
    ("sec3::s2", "Post-run inspection confirmed zero delamination along the ceramic insulator seams."),
)
SYNTHETIC_REPEAT_PAIR: tuple[str, str] = ("sec1::s0", "sec3::s1")

# Newly invented synthetic multi-section technical sentences for opt-in D-192 P1/P2
# loopback benchmarking (12 sentences across 3 sections; zero private or corpus text).
# Deterministically triggers:
# - redundancy (D-194/D-198): sec1::s0 <-> sec3::s1
# - contextual_density (D-192 P1 / D-197): sec1::s3 (low-concrete-density metadiscourse)
# - cross_section_consistency (D-192 P2 / D-198): sec2::s3 <-> sec3::s3 (quantity conflict)
SYNTHETIC_D192_BENCH_ITEMS: tuple[tuple[str, str], ...] = (
    ("sec1::s0", _SYNTHETIC_REPEAT_SENTENCE),
    ("sec1::s1", "Optical interferometers recorded axial displacement at ten kilohertz without aliasing."),
    ("sec1::s2", "Each titanium fixture was annealed for six hours prior to baseline mounting."),
    ("sec1::s3", "In this section, we will discuss the general approach in general terms."),
    ("sec2::s0", "Acoustic damping pads isolated floor vibrations below forty hertz during acquisition."),
    ("sec2::s1", "Differential pressure gauges sampled the manifold every fifty milliseconds."),
    ("sec2::s2", "Flow velocity profiles flattened once the upstream diffuser mesh was installed."),
    ("sec2::s3", "The cooling manifold pressure drop measured 18.5 kPa during steady-state operation."),
    ("sec3::s0", "Power dissipation scaled quadratically with coil current across the test envelope."),
    ("sec3::s1", _SYNTHETIC_REPEAT_SENTENCE),
    ("sec3::s2", "Post-run inspection confirmed zero delamination along the ceramic insulator seams."),
    ("sec3::s3", "The cooling manifold pressure drop measured 31.2 kPa during steady-state operation."),
)
SYNTHETIC_D192_REPEAT_PAIR: tuple[str, str] = ("sec1::s0", "sec3::s1")

# Newly invented synthetic technical source facts aligned with SYNTHETIC_D192_BENCH_ITEMS
# for opt-in D-192 P3 source-coverage benchmarking (zero private or corpus text):
# - fact_01 matches sec1::s1 verbatim (addressed_source_item under hash-stub and BGE-M3)
# - fact_02 and fact_03 are omitted from SYNTHETIC_D192_BENCH_ITEMS (unaddressed_source_item)
SYNTHETIC_D192_SOURCE_FACTS: tuple[dict[str, str], ...] = (
    {
        "fact_id": "fact_01",
        "text": "Optical interferometers recorded axial displacement at ten kilohertz without aliasing.",
        "source_id": "synth-spec-a",
        "heading": "instrumentation",
    },
    {
        "fact_id": "fact_02",
        "text": "Helium mass spectrometry verified vacuum chamber leak rates below ten to the minus nine mbar liters per second.",
        "source_id": "synth-spec-b",
        "heading": "vacuum_integrity",
    },
    {
        "fact_id": "fact_03",
        "text": "Sapphire observation viewports withstood differential hydrostatic loading up to twelve megapascals.",
        "source_id": "synth-spec-c",
        "heading": "mechanical_envelope",
    },
)

SCALED_BENCH_SECTIONS: tuple[str, ...] = (
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
)
SCALED_BENCH_PRIMARY_REPEAT_PAIR: tuple[str, str] = ("introduction::s0", "discussion::s0")
_SCALED_REPEAT_SENTENCE_2 = (
    "Cryogenic valve actuation latency remained under fourteen milliseconds throughout endurance testing."
)
_SCALED_INSTRUMENTS: tuple[str, ...] = (
    "Laser vibrometers",
    "Capacitive probes",
    "Piezoelectric transducers",
    "Platinum resistance sensors",
    "Hall-effect gaussmeters",
    "Ultrasonic flowmeters",
    "Quartz microbalances",
    "Fiber Bragg gratings",
)
_SCALED_METRICS: tuple[str, ...] = (
    "harmonic phase lag",
    "thermal boundary conductance",
    "radial bearing runout",
    "dielectric loss tangent",
    "laminar shear stress",
    "magnetic flux density",
    "acoustic impedance shift",
    "spectral linewidth drift",
)
_SCALED_SUBSYSTEMS: tuple[str, ...] = (
    "titanium stator housing",
    "ceramic waveguide junction",
    "copper heat exchanger",
    "borosilicate observation cell",
    "stainless vacuum bellows",
    "tungsten emitter assembly",
    "graphite collimator ring",
)
_SCALED_REGIMES: tuple[str, ...] = (
    "isothermal soak intervals",
    "stepped current ramps",
    "low-pressure purge cycles",
    "continuous duty sweeps",
    "cold-start transients",
)


def build_scaled_bench_items(n_sentences: int) -> tuple[dict[str, object], ...]:
    """Generate a deterministic multi-section synthetic benchmark document of n_sentences >= 12.

    Uses newly invented synthetic technical sentences only (zero private or corpus text),
    cycling across introduction, methods, results, discussion, and conclusion with varied
    section lengths, controlled cross-section repeat pairs, quantity/date conflicts, and
    low-concrete-density metadiscourse sentences.
    """
    if _is_bool(n_sentences) or not isinstance(n_sentences, int) or n_sentences < 12:
        raise ValueError(f"n_sentences must be an int >= 12, got {n_sentences!r}")

    # Weighted cycle across the 5 sections so section lengths are always varied.
    cycle = (0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1)
    sec_counts = [0] * len(SCALED_BENCH_SECTIONS)
    for i in range(n_sentences):
        sec_counts[cycle[i % len(cycle)]] += 1

    has_second_repeat = sec_counts[1] >= 4 and sec_counts[4] >= 3
    fixed_texts: dict[tuple[str, int], str] = {
        ("introduction", 0): _SYNTHETIC_REPEAT_SENTENCE,
        (
            "introduction",
            1,
        ): "Optical interferometers recorded axial displacement at ten kilohertz without aliasing.",
        (
            "introduction",
            2,
        ): "In this section, we will discuss the general approach in general terms.",
        (
            "methods",
            0,
        ): "The cooling manifold pressure drop measured 18.5 kPa during steady-state operation.",
        (
            "methods",
            1,
        ): "The turbine baseline campaign started in 2021 for assembly calibration.",
        (
            "results",
            0,
        ): "The cooling manifold pressure drop measured 31.2 kPa during steady-state operation.",
        ("discussion", 0): _SYNTHETIC_REPEAT_SENTENCE,
        (
            "conclusion",
            0,
        ): "The turbine baseline campaign started in 2024 for assembly calibration.",
    }
    if has_second_repeat:
        fixed_texts[("methods", 3)] = _SCALED_REPEAT_SENTENCE_2
        fixed_texts[("conclusion", 2)] = _SCALED_REPEAT_SENTENCE_2
    if sec_counts[3] >= 4:
        fixed_texts[("discussion", 3)] = (
            "Overall, the general framework provides a broad context for the main considerations."
        )

    items: list[dict[str, object]] = []
    fill_idx = 0
    for sec_name, count in zip(SCALED_BENCH_SECTIONS, sec_counts, strict=True):
        for local_idx in range(count):
            nid = f"{sec_name}::s{local_idx}"
            text = fixed_texts.get((sec_name, local_idx))
            if text is None:
                inst = _SCALED_INSTRUMENTS[fill_idx % len(_SCALED_INSTRUMENTS)]
                metric = _SCALED_METRICS[(fill_idx * 3 + 1) % len(_SCALED_METRICS)]
                subsys = _SCALED_SUBSYSTEMS[(fill_idx * 5 + 2) % len(_SCALED_SUBSYSTEMS)]
                regime = _SCALED_REGIMES[(fill_idx * 7 + 3) % len(_SCALED_REGIMES)]
                text = (
                    f"{inst} logged {metric} along the {subsys} during "
                    f"{regime} in trial {fill_idx + 1}."
                )
                fill_idx += 1
            items.append(
                {
                    "id": nid,
                    "section_id": sec_name,
                    "text": text,
                    "hash": node_hash(text),
                }
            )
    return tuple(items)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_safe_out_path(out_path: Path | str) -> Path:
    """Refuse writes into tracked repository paths outside output/ or private corpus paths."""
    resolved = Path(out_path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused output path {out_path}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"refused: output path {out_path} lies inside tracked repository {root} "
                    "outside output/"
                )
    return resolved


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".ly01_bench_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_section_id(node: DirtyNode) -> str:
    """Resolve section_id from DirtyNode or structured node_id prefix for HTTP /v1/batch."""
    if node.section_id:
        return node.section_id
    for delim in _SECTION_DELIMITERS:
        if delim in node.node_id:
            prefix = node.node_id.split(delim, 1)[0].strip()
            if prefix:
                return prefix
    return node.node_id


def make_hash_stub_embedder(dim: int = 1024) -> Callable[[tuple[DirtyNode, ...]], list[list[float]]]:
    """Return a deterministic offline unit-vector embedder for zero-GPU tests and smoke runs."""
    if _is_bool(dim) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"dim must be a positive int, got {dim!r}")

    def embed_fn(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for node in nodes:
            key = node.text.strip().encode("utf-8")
            digest = hashlib.sha256(key).digest()
            seed = int.from_bytes(digest[:16], "big")
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(dim, dtype=np.float64)
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0 or not math.isfinite(norm):
                vec = np.zeros(dim, dtype=np.float64)
                vec[0] = 1.0
            else:
                vec = vec / norm
            vectors.append(vec.astype(np.float32).tolist())
        return vectors

    embed_fn.model_id = "hash-stub"  # type: ignore[attr-defined]
    embed_fn.device_name = "cpu"  # type: ignore[attr-defined]
    embed_fn.precision = "fp32"  # type: ignore[attr-defined]
    embed_fn.load_s = 0.0  # type: ignore[attr-defined]
    embed_fn.dim = dim  # type: ignore[attr-defined]
    return embed_fn


def make_bge_m3_embedder(
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    *,
    device: str = "cuda",
    batch_size: int = 32,
    max_length: int = 512,
    local_files_only: bool = True,
) -> Callable[[tuple[DirtyNode, ...]], list[list[float]]]:
    """Return an offline BGE-M3 CLS+L2 sentence embedder with lazy torch/transformers imports."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"model_id must be a non-empty string, got {model_id!r}")
    if device not in ("cuda", "cpu"):
        raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")
    if _is_bool(batch_size) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if _is_bool(max_length) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError(f"max_length must be a positive int, got {max_length!r}")
    if local_files_only is not True:
        raise ValueError("local_files_only must be True to enforce offline invariant I9")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    # Lazy-import torch and transformers inside the factory body only (Gate Python stays clean).
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU requested for BGE-M3 embedder, but CUDA is not available")

    torch_device = torch.device(device)
    device_name = (
        torch.cuda.get_device_name(torch_device) if device == "cuda" else "cpu"
    )
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(torch_device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model = model.to(torch_device)
    model.eval()
    load_s = round(time.perf_counter() - t0, 4)

    use_bf16 = device == "cuda"
    lock = threading.Lock()

    def embed_fn(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
        if not nodes:
            return []
        texts = [node.text for node in nodes]
        vectors: list[list[float]] = []
        with lock, torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(torch_device, non_blocking=use_bf16) for k, v in encoded.items()}
                cast_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with cast_ctx:
                    outputs = model(**encoded)
                # Match analysis/live_distill._embed_bge_m3_cuda: CLS pooling + L2 normalization.
                cls_emb = outputs.last_hidden_state[:, 0].float()
                norm_emb = F.normalize(cls_emb, p=2, dim=-1)
                vectors.extend(norm_emb.cpu().tolist())
        return vectors

    def peak_vram_mb() -> float | None:
        if device != "cuda":
            return None
        return round(float(torch.cuda.max_memory_allocated(torch_device)) / (1024.0 ** 2), 2)

    embed_fn.model_id = model_id  # type: ignore[attr-defined]
    embed_fn.device_name = device_name  # type: ignore[attr-defined]
    embed_fn.precision = "bf16" if use_bf16 else "fp32"  # type: ignore[attr-defined]
    embed_fn.load_s = load_s  # type: ignore[attr-defined]
    embed_fn.peak_vram_mb = peak_vram_mb  # type: ignore[attr-defined]
    return embed_fn


def _coerce_entailment_result(raw: Any) -> EntailmentResult:
    """Ensure an NLI scorer output is an EntailmentResult instance."""
    if isinstance(raw, EntailmentResult):
        return raw
    if (
        hasattr(raw, "entailment_prob")
        and hasattr(raw, "neutral_prob")
        and hasattr(raw, "contradiction_prob")
    ):
        p_ent = float(raw.entailment_prob)
        p_neu = float(raw.neutral_prob)
        p_con = float(raw.contradiction_prob)
        label = getattr(raw, "label", None)
        if label not in (LABEL_ENTAILS, LABEL_NEUTRAL, LABEL_CONTRADICTS):
            if p_con >= p_ent and p_con >= p_neu:
                label = LABEL_CONTRADICTS
            elif p_ent >= p_neu:
                label = LABEL_ENTAILS
            else:
                label = LABEL_NEUTRAL
        return EntailmentResult(
            label=label,
            entailment_prob=p_ent,
            neutral_prob=p_neu,
            contradiction_prob=p_con,
            rationale=str(getattr(raw, "rationale", "")),
        )
    raise TypeError(
        "nli_fn must return EntailmentResult (or object with entailment_prob, "
        f"neutral_prob, contradiction_prob), got {type(raw).__name__}"
    )


def _adapt_nli_for_contextual_density(
    nli_scorer: Callable[[str, str], Any],
) -> Callable[[str, str], float]:
    """Adapt an EntailmentResult-returning scorer to contextual_density's float entailment_fn."""

    def _to_prob(res: Any) -> float:
        if isinstance(res, EntailmentResult):
            return float(res.entailment_prob)
        if hasattr(res, "entailment_prob"):
            return float(res.entailment_prob)
        return float(res)

    def _entailment_prob(premise: str, hypothesis: str) -> float:
        return _to_prob(nli_scorer(premise, hypothesis))

    raw_batch = getattr(nli_scorer, "score_batch", None)
    if callable(raw_batch):
        def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[float]:
            pair_list = list(pairs)
            if not pair_list:
                return []
            raw_results = raw_batch(pair_list)
            if len(raw_results) != len(pair_list):
                raise ValueError(
                    f"score_batch returned {len(raw_results)} results for {len(pair_list)} pairs"
                )
            return [_to_prob(res) for res in raw_results]

        _entailment_prob.score_batch = _score_batch  # type: ignore[attr-defined]

    return _entailment_prob


def _adapt_nli_for_entailment_result(
    nli_scorer: Callable[[str, str], Any],
) -> Callable[[str, str], EntailmentResult]:
    """Adapt an NLI scorer so cross_section_consistency and source_coverage always receive EntailmentResult."""

    def _score(premise: str, hypothesis: str) -> EntailmentResult:
        return _coerce_entailment_result(nli_scorer(premise, hypothesis))

    raw_batch = getattr(nli_scorer, "score_batch", None)
    if callable(raw_batch):
        def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
            pair_list = list(pairs)
            if not pair_list:
                return []
            raw_results = raw_batch(pair_list)
            if len(raw_results) != len(pair_list):
                raise ValueError(
                    f"score_batch returned {len(raw_results)} results for {len(pair_list)} pairs"
                )
            return [_coerce_entailment_result(res) for res in raw_results]

        _score.score_batch = _score_batch  # type: ignore[attr-defined]

    return _score


def _resolve_local_hf_model_path(model_id: str) -> str:
    """Resolve a HuggingFace repo ID to its locally cached snapshot directory if present."""
    direct = Path(model_id)
    if direct.is_dir():
        return str(direct)
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        for snap in sorted(repo_dir.iterdir()):
            if snap.is_dir() and (snap / "config.json").is_file():
                return str(snap)
    return model_id


def _build_standalone_deberta_nli_fn(
    model_id: str = DEFAULT_NLI_MODEL_ID,
    *,
    batch_size: int = 32,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Offline local DeBERTa-NLI builder with batched GPU inference and lazy torch/transformers imports (I9)."""
    if _is_bool(batch_size) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(resolved, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    model.eval()

    id2label = getattr(model.config, "id2label", None) or {}
    entail_idx, neutral_idx, contra_idx = 0, 1, 2
    for idx_raw, lbl in id2label.items():
        idx = int(idx_raw)
        low = str(lbl).lower()
        if "entail" in low:
            entail_idx = idx
        elif "neutral" in low:
            neutral_idx = idx
        elif "contra" in low:
            contra_idx = idx

    stats: dict[str, Any] = {"device": device, "calls": 0, "elapsed_s": 0.0}

    def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        t0 = time.perf_counter()
        results: list[EntailmentResult] = []
        with torch.inference_mode():
            for start in range(0, len(pair_list), batch_size):
                chunk = pair_list[start : start + batch_size]
                premises = [p for p, _ in chunk]
                hypotheses = [h for _, h in chunk]
                enc = tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                logits = model(**enc).logits.float()
                probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()
                for probs in probs_batch:
                    p_ent = max(0.0, min(1.0, float(probs[entail_idx])))
                    p_neu = max(0.0, min(1.0, float(probs[neutral_idx])))
                    p_con = max(0.0, min(1.0, float(probs[contra_idx])))
                    total = p_ent + p_neu + p_con
                    if total > 0.0:
                        p_ent, p_neu, p_con = p_ent / total, p_neu / total, p_con / total
                    else:
                        p_ent, p_neu, p_con = 0.0, 1.0, 0.0
                    if p_con >= p_ent and p_con >= p_neu:
                        label = LABEL_CONTRADICTS
                    elif p_ent >= p_neu:
                        label = LABEL_ENTAILS
                    else:
                        label = LABEL_NEUTRAL
                    results.append(
                        EntailmentResult(
                            label=label,
                            entailment_prob=p_ent,
                            neutral_prob=p_neu,
                            contradiction_prob=p_con,
                            rationale="",
                        )
                    )
        stats["calls"] += len(pair_list)
        stats["elapsed_s"] += time.perf_counter() - t0
        return results

    def _score(premise: str, hypothesis: str) -> EntailmentResult:
        return _score_batch([(premise, hypothesis)])[0]

    _score.score_batch = _score_batch  # type: ignore[attr-defined]
    return _score, stats


def load_local_nli_scorer(
    model_id: str = DEFAULT_NLI_MODEL_ID,
    *,
    batch_size: int = 32,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Lazy-load an offline local DeBERTa-NLI scorer with batched GPU scoring wrapped in a threading.Lock (I9)."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"model_id must be a non-empty string, got {model_id!r}")
    if _is_bool(batch_size) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    # Use standalone offline builder directly so batched GPU score_batch is always available
    # while keeping torch/transformers lazily imported inside the builder body (I9).
    t0 = time.perf_counter()
    raw_scorer, raw_stats = _build_standalone_deberta_nli_fn(model_id, batch_size=batch_size)
    load_s = round(time.perf_counter() - t0, 4)

    stats: dict[str, Any] = {
        "device": raw_stats.get("device", "unknown"),
        "calls": int(raw_stats.get("calls", 0)),
        "batches": 0,
        "elapsed_s": float(raw_stats.get("elapsed_s", 0.0)),
        "load_s": load_s,
        "model_id": model_id,
        "batch_size": batch_size,
    }

    lock = threading.Lock()
    raw_batch = getattr(raw_scorer, "score_batch", None)

    def thread_safe_scorer(premise: str, hypothesis: str) -> EntailmentResult:
        with lock:
            t_call = time.perf_counter()
            res = _coerce_entailment_result(raw_scorer(premise, hypothesis))
            stats["calls"] += 1
            stats["elapsed_s"] += time.perf_counter() - t_call
            return res

    def thread_safe_score_batch(pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        with lock:
            t_call = time.perf_counter()
            if callable(raw_batch):
                raw_results = raw_batch(pair_list)
                if len(raw_results) != len(pair_list):
                    raise ValueError(
                        f"score_batch returned {len(raw_results)} results for {len(pair_list)} pairs"
                    )
                coerced = [_coerce_entailment_result(res) for res in raw_results]
            else:
                coerced = [
                    _coerce_entailment_result(raw_scorer(premise, hypothesis))
                    for premise, hypothesis in pair_list
                ]
            stats["calls"] += len(pair_list)
            stats["batches"] += 1
            stats["elapsed_s"] += time.perf_counter() - t_call
            return coerced

    thread_safe_scorer.score_batch = thread_safe_score_batch  # type: ignore[attr-defined]
    thread_safe_scorer.model_id = model_id  # type: ignore[attr-defined]
    thread_safe_scorer.load_s = load_s  # type: ignore[attr-defined]
    thread_safe_scorer.device_name = stats.get("device", "unknown")  # type: ignore[attr-defined]
    return thread_safe_scorer, stats


def make_onnx_move_classifier(
    onnx_path: str | os.PathLike[str],
    *,
    method_ref: str | None = None,
    intra_op_num_threads: int = 1,
) -> Callable[[tuple[DirtyNode, ...], Sequence[Sequence[float]]], tuple[Signal, ...]]:
    """Load an offline CPU OnnxClassifier and return a fast-path provisional move classify_fn."""
    resolved_path = Path(onnx_path)
    clf = OnnxClassifier.load(resolved_path, intra_op_num_threads=intra_op_num_threads)
    if method_ref is None:
        resolved_ref = f"onnx/{resolved_path.name}"
    elif isinstance(method_ref, str) and method_ref.strip():
        resolved_ref = method_ref.strip()
    else:
        raise ValueError(f"method_ref must be None or a non-empty string, got {method_ref!r}")

    def classify_fn(
        nodes: tuple[DirtyNode, ...],
        embeddings: Sequence[Sequence[float]],
    ) -> tuple[Signal, ...]:
        if not nodes:
            if len(embeddings) != 0:
                raise ValueError(f"expected 0 embeddings for 0 nodes, got {len(embeddings)}")
            return ()
        if len(embeddings) != len(nodes):
            raise ValueError(
                f"embedding count {len(embeddings)} does not match node count {len(nodes)}"
            )
        probs_batch = clf.predict_proba(embeddings, level="sentence")
        computed_at = _utc_now_iso()
        signals: list[Signal] = []
        for node, probs in zip(nodes, probs_batch, strict=True):
            best_idx = max(range(len(probs)), key=probs.__getitem__)
            top_prob = max(0.0, min(1.0, float(probs[best_idx])))
            signals.append(
                Signal(
                    node_id=node.node_id,
                    level="sentence",
                    kind="move",
                    value=clf.labels[best_idx],
                    confidence=top_prob,
                    method_ref=resolved_ref,
                    layer="provisional",
                    computed_at=computed_at,
                )
            )
        return tuple(signals)

    classify_fn.onnx_kind = clf.kind  # type: ignore[attr-defined]
    classify_fn.onnx_dim = clf.dim  # type: ignore[attr-defined]
    classify_fn.onnx_labels = clf.labels  # type: ignore[attr-defined]
    classify_fn.calibrator_method = clf.calibrator_method  # type: ignore[attr-defined]
    classify_fn.method_ref = resolved_ref  # type: ignore[attr-defined]
    return classify_fn


def _apply_temperature_to_probs(probs: Sequence[float], temperature: float) -> list[float]:
    """Apply PT-04 temperature scaling to a probability vector (matching analysis.calibration._scale)."""
    eps = 1e-12
    scaled = [math.log(max(float(v), eps)) / temperature for v in probs]
    max_val = max(scaled)
    exps = [math.exp(v - max_val) for v in scaled]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        n = len(scaled)
        return [1.0 / n] * n if n else []
    return [e / total for e in exps]


def load_mark_onnx_heads(
    summary_path: str | os.PathLike[str],
    *,
    intra_op_num_threads: int = 1,
) -> tuple[dict[str, Any], ...]:
    """Load distilled G-04 binary mark CPU ONNX heads from a distill_marks_summary.json (I4, I8, I9)."""
    if isinstance(summary_path, str) and not summary_path.strip():
        raise ValueError("marks summary path must be non-empty")
    resolved = Path(summary_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"marks summary JSON not found: {resolved}")
    raw_text = resolved.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed marks summary JSON at {resolved}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise ValueError(f"marks summary JSON at {resolved} must be an object")
    marks_map = data.get("marks")
    if not isinstance(marks_map, Mapping) or not marks_map:
        raise ValueError(f"marks summary JSON at {resolved} must contain a non-empty 'marks' mapping")

    heads: list[dict[str, Any]] = []
    for mark_name in sorted(marks_map.keys()):
        if not isinstance(mark_name, str) or not mark_name.strip():
            raise ValueError(f"invalid mark name {mark_name!r} in {resolved}")
        clean_mark = lint_non_directive_label(mark_name.strip())
        entry = marks_map[mark_name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"mark entry for {clean_mark!r} must be a mapping")

        active_source = entry.get("active_source")
        calibration = entry.get("calibration")
        if active_source == "candidate":
            raw_onnx_path = None
            if isinstance(calibration, Mapping):
                cal_path = calibration.get("onnx_path")
                if isinstance(cal_path, str) and cal_path.strip():
                    raw_onnx_path = cal_path.strip()
            if raw_onnx_path is None:
                entry_path = entry.get("onnx_path")
                if isinstance(entry_path, str) and entry_path.strip():
                    raw_onnx_path = entry_path.strip()
        elif active_source == "baseline":
            base_path = entry.get("baseline_onnx_path")
            raw_onnx_path = base_path.strip() if isinstance(base_path, str) and base_path.strip() else None
        else:
            raise ValueError(
                f"mark {clean_mark!r} has unsupported active_source {active_source!r}; "
                "expected 'candidate' or 'baseline'"
            )

        if raw_onnx_path is None:
            raise ValueError(
                f"mark {clean_mark!r} (active_source={active_source!r}) missing ONNX model path"
            )
        onnx_file = Path(raw_onnx_path)
        if not onnx_file.is_file():
            raise FileNotFoundError(
                f"ONNX model for mark {clean_mark!r} does not exist: {onnx_file}"
            )

        clf = OnnxClassifier.load(onnx_file, intra_op_num_threads=intra_op_num_threads)
        if "present" not in clf.labels:
            raise ValueError(
                f"mark {clean_mark!r} ONNX head labels {clf.labels!r} missing 'present'"
            )
        present_index = clf.labels.index("present")

        temperature = 1.0
        if isinstance(calibration, Mapping):
            raw_temp = calibration.get("temperature")
            if (
                not _is_bool(raw_temp)
                and isinstance(raw_temp, (int, float))
                and math.isfinite(float(raw_temp))
                and float(raw_temp) > 0.0
            ):
                temperature = float(raw_temp)

        tau_present = 0.50
        threshold_tuning = entry.get("threshold_tuning")
        if isinstance(threshold_tuning, Mapping):
            raw_tau = threshold_tuning.get("tau_present")
            if (
                not _is_bool(raw_tau)
                and isinstance(raw_tau, (int, float))
                and math.isfinite(float(raw_tau))
                and 0.0 < float(raw_tau) < 1.0
            ):
                tau_present = float(raw_tau)

        heads.append(
            {
                "mark": clean_mark,
                "classifier": clf,
                "onnx_path": str(onnx_file),
                "active_source": active_source,
                "model_kind": clf.kind,
                "temperature": temperature,
                "tau_present": tau_present,
                "present_index": present_index,
                "calibrator_baked": clf.calibrator_method == "temperature",
            }
        )

    return tuple(heads)


def make_marks_onnx_detector(
    heads: Sequence[Mapping[str, Any]],
    *,
    method_ref: str = DEFAULT_MARKS_METHOD_REF,
) -> Callable[[tuple[DirtyNode, ...], Sequence[Sequence[float]]], tuple[dict[str, Any], ...]]:
    """Return a CPU ONNX multi-mark detector reusing batch embeddings (I4, I6, I8, D-197, I9)."""
    if not isinstance(heads, Sequence) or isinstance(heads, (str, bytes)) or not heads:
        raise ValueError("heads must be a non-empty sequence of loaded mark head mappings")
    if not isinstance(method_ref, str) or not method_ref.strip():
        raise ValueError(f"method_ref must be a non-empty string, got {method_ref!r}")

    clean_ref = lint_non_directive_label(method_ref.strip())
    signal_kind = lint_non_directive_label("mark")
    signal_layer = lint_non_directive_label("provisional")

    resolved_heads: list[dict[str, Any]] = []
    for idx, head in enumerate(heads):
        if not isinstance(head, Mapping):
            raise ValueError(f"head at index {idx} must be a mapping")
        mark_name = head.get("mark")
        if not isinstance(mark_name, str) or not mark_name.strip():
            raise ValueError(f"head at index {idx} missing non-empty 'mark' name")
        clean_mark = lint_non_directive_label(mark_name.strip())
        clf = head.get("classifier")
        if clf is None or not callable(getattr(clf, "predict_proba", None)):
            raise ValueError(f"head {clean_mark!r} missing classifier with predict_proba")
        labels = getattr(clf, "labels", ())
        if "present" in labels:
            present_idx = int(head.get("present_index", labels.index("present")))
        elif "present_index" in head:
            present_idx = int(head["present_index"])
        else:
            raise ValueError(f"head {clean_mark!r} missing 'present' label")

        raw_temp = head.get("temperature", 1.0)
        if (
            _is_bool(raw_temp)
            or not isinstance(raw_temp, (int, float))
            or not math.isfinite(float(raw_temp))
            or float(raw_temp) <= 0.0
        ):
            raise ValueError(f"head {clean_mark!r} temperature must be finite and > 0, got {raw_temp!r}")
        temperature = float(raw_temp)

        raw_tau = head.get("tau_present", 0.50)
        if (
            _is_bool(raw_tau)
            or not isinstance(raw_tau, (int, float))
            or not math.isfinite(float(raw_tau))
            or not (0.0 < float(raw_tau) < 1.0)
        ):
            raise ValueError(f"head {clean_mark!r} tau_present must be in (0, 1), got {raw_tau!r}")
        tau_present = float(raw_tau)

        head_kind = str(head.get("model_kind") or getattr(clf, "kind", "unknown"))
        active_source = str(head.get("active_source") or "candidate")
        lint_non_directive_label(head_kind)
        lint_non_directive_label(active_source)
        calibrator_baked = bool(
            head.get("calibrator_baked", getattr(clf, "calibrator_method", None) == "temperature")
        )
        resolved_heads.append(
            {
                "mark": clean_mark,
                "classifier": clf,
                "present_index": present_idx,
                "temperature": temperature,
                "tau_present": tau_present,
                "model_kind": head_kind,
                "active_source": active_source,
                "calibrator_baked": calibrator_baked,
            }
        )

    all_onnx_same_dim = (
        all(isinstance(h["classifier"], OnnxClassifier) for h in resolved_heads)
        and len({h["classifier"].dim for h in resolved_heads}) == 1
    )
    shared_onnx_dim = resolved_heads[0]["classifier"].dim if all_onnx_same_dim else None

    def marks_fn(
        nodes: tuple[DirtyNode, ...],
        embeddings: Sequence[Sequence[float]],
    ) -> tuple[dict[str, Any], ...]:
        if len(embeddings) != len(nodes):
            raise ValueError(
                f"embedding count {len(embeddings)} does not match node count {len(nodes)}"
            )
        if not nodes:
            return ()

        batch_input: Any = (
            validate_sentence_batch(embeddings, shared_onnx_dim, level="sentence")
            if shared_onnx_dim is not None
            else embeddings
        )

        computed_at = _utc_now_iso()
        emitted: list[dict[str, Any]] = []
        for head in resolved_heads:
            clf = head["classifier"]
            present_idx = head["present_index"]
            temperature = head["temperature"]
            tau_present = head["tau_present"]
            mark_name = head["mark"]
            head_kind = head["model_kind"]
            active_source = head["active_source"]
            calibrator_baked = head["calibrator_baked"]

            probs_batch = clf.predict_proba(batch_input, level="sentence")
            for node, raw_probs in zip(nodes, probs_batch, strict=True):
                probs = (
                    raw_probs
                    if calibrator_baked or temperature == 1.0
                    else _apply_temperature_to_probs(raw_probs, temperature)
                )
                prob_present = max(0.0, min(1.0, float(probs[present_idx])))
                if prob_present >= tau_present:
                    rounded_prob = round(prob_present, 6)
                    emitted.append(
                        {
                            "node_id": node.node_id,
                            "level": "sentence",
                            "kind": signal_kind,
                            "value": {
                                "mark": mark_name,
                                "present": True,
                                "prob": rounded_prob,
                                "threshold": round(tau_present, 6),
                                "model_kind": head_kind,
                                "active_source": active_source,
                            },
                            "confidence": rounded_prob,
                            "method_ref": clean_ref,
                            "layer": signal_layer,
                            "computed_at": computed_at,
                        }
                    )
        return tuple(emitted)

    marks_fn.head_count = len(resolved_heads)  # type: ignore[attr-defined]
    marks_fn.mark_names = tuple(h["mark"] for h in resolved_heads)  # type: ignore[attr-defined]
    marks_fn.method_ref = clean_ref  # type: ignore[attr-defined]
    return marks_fn


def make_objective_redundancy_detector(
    *,
    threshold: float = 0.85,
    limit: int = 25,
    min_chars: int = 20,
    method_ref: str = DEFAULT_REDUNDANCY_METHOD_REF,
) -> Callable[[tuple[DirtyNode, ...], Sequence[Sequence[float]]], tuple[Signal, ...]]:
    """Return a D-194 objective paired repetition detector backed by RD-01 redundant_pairs."""
    if _is_bool(threshold) or not isinstance(threshold, (int, float)) or not (-1.0 < float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in (-1, 1], got {threshold!r}")
    if limit is not None and (_is_bool(limit) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be None or a positive int, got {limit!r}")
    if _is_bool(min_chars) or not isinstance(min_chars, int) or min_chars < 0:
        raise ValueError(f"min_chars must be an int >= 0, got {min_chars!r}")
    if not isinstance(method_ref, str) or not method_ref.strip():
        raise ValueError(f"method_ref must be a non-empty string, got {method_ref!r}")

    clean_ref = method_ref.strip()
    thresh = float(threshold)

    def redundancy_fn(
        nodes: tuple[DirtyNode, ...],
        embeddings: Sequence[Sequence[float]],
    ) -> tuple[Signal, ...]:
        if len(embeddings) != len(nodes):
            raise ValueError(
                f"embedding count {len(embeddings)} does not match node count {len(nodes)}"
            )
        if len(nodes) < 2:
            return ()

        units: list[Unit] = []
        text_by_id: dict[str, str] = {}
        for idx, (node, emb) in enumerate(zip(nodes, embeddings, strict=True)):
            stripped = node.text.strip()
            if len(stripped) < min_chars:
                continue
            text_by_id[node.node_id] = stripped
            units.append(
                Unit(
                    node_id=node.node_id,
                    section_id=_resolve_section_id(node),
                    index=idx,
                    vector=LevelVector(Level.SENTENCE, emb),
                )
            )
        if len(units) < 2:
            return ()

        pairs = redundant_pairs(units, threshold=thresh, limit=limit)
        if not pairs:
            return ()

        computed_at = _utc_now_iso()
        signals: list[Signal] = []
        for pair in pairs:
            conf = max(0.0, min(1.0, float(pair.score)))
            sim_val = round(float(pair.score), 4)
            first_text = text_by_id.get(pair.first, "")
            second_text = text_by_id.get(pair.second, "")
            # D-194 / D-197 / D-198: surface both sides of every repeated pair objectively
            # with both passages carried together so UIs need not scroll back and forth;
            # never judge intentionality vs redundancy or emit prescriptive labels.
            signals.append(
                Signal(
                    node_id=pair.first,
                    level="sentence",
                    kind="redundancy",
                    value={
                        "other_node_id": pair.second,
                        "similarity": sim_val,
                        "section_a": pair.first_section,
                        "section_b": pair.second_section,
                        "self_text": first_text,
                        "other_text": second_text,
                        "observation": "repeated_passage",
                    },
                    confidence=conf,
                    method_ref=clean_ref,
                    layer="provisional",
                    computed_at=computed_at,
                )
            )
            signals.append(
                Signal(
                    node_id=pair.second,
                    level="sentence",
                    kind="redundancy",
                    value={
                        "other_node_id": pair.first,
                        "similarity": sim_val,
                        "section_a": pair.second_section,
                        "section_b": pair.first_section,
                        "self_text": second_text,
                        "other_text": first_text,
                        "observation": "repeated_passage",
                    },
                    confidence=conf,
                    method_ref=clean_ref,
                    layer="provisional",
                    computed_at=computed_at,
                )
            )
        return tuple(signals)

    return redundancy_fn


def make_contextual_density_detector(
    *,
    min_chars: int = 20,
    max_concrete_density: float = DEFAULT_MAX_CONCRETE_DENSITY,
    entailment_fn: Callable[[str, str], float] | None = None,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    method_ref: str = FLUFF_METHOD_REF,
) -> Callable[[tuple[DirtyNode, ...]], tuple[dict[str, Any], ...]]:
    """Return a pure-CPU D-192 P1 contextual density / restatement detector (I4, I8, D-197, I9)."""
    if _is_bool(min_chars) or not isinstance(min_chars, int) or min_chars < 0:
        raise ValueError(f"min_chars must be an int >= 0, got {min_chars!r}")
    if (
        _is_bool(max_concrete_density)
        or not isinstance(max_concrete_density, (int, float))
        or not math.isfinite(float(max_concrete_density))
        or not (0.0 <= float(max_concrete_density) <= 1.0)
    ):
        raise ValueError(f"max_concrete_density must be in [0, 1], got {max_concrete_density!r}")
    if entailment_fn is not None and not callable(entailment_fn):
        raise TypeError("entailment_fn must be callable or None")
    if (
        _is_bool(entailment_threshold)
        or not isinstance(entailment_threshold, (int, float))
        or not math.isfinite(float(entailment_threshold))
        or not (0.0 < float(entailment_threshold) <= 1.0)
    ):
        raise ValueError(f"entailment_threshold must be in (0, 1], got {entailment_threshold!r}")
    if _is_bool(context_window) or not isinstance(context_window, int) or context_window < 1:
        raise ValueError(f"context_window must be an int >= 1, got {context_window!r}")
    if not isinstance(method_ref, str) or not method_ref.strip():
        raise ValueError(f"method_ref must be a non-empty string, got {method_ref!r}")

    clean_ref = lint_non_directive_label(method_ref.strip())
    density_cap = float(max_concrete_density)
    ent_thresh = float(entailment_threshold)
    active_flag = SignalFlag("contextual_density", ("G-04",), enabled=True)

    def contextual_density_fn(nodes: tuple[DirtyNode, ...]) -> tuple[dict[str, Any], ...]:
        if not nodes:
            return ()

        grouped: dict[str, list[DirtyNode]] = {}
        for node in nodes:
            if len(node.text.strip()) < min_chars:
                continue
            sec_id = _resolve_section_id(node)
            grouped.setdefault(sec_id, []).append(node)
        if not grouped:
            return ()

        sentences: list[SentenceInfo] = []
        sent_by_id: dict[str, SentenceInfo] = {}
        for sec_id, sec_nodes in grouped.items():
            for node in sec_nodes:
                stripped = node.text.strip()
                info = SentenceInfo(
                    node_id=node.node_id,
                    section_id=sec_id,
                    section_type=sec_id,
                    text=stripped,
                    role="other",
                    marks=(),
                )
                sentences.append(info)
                sent_by_id[node.node_id] = info

        candidates = detect_fluff(
            sentences,
            entailment_fn=entailment_fn,
            entailment_threshold=ent_thresh,
            max_concrete_density=density_cap,
            context_window=context_window,
        )
        if not candidates:
            return ()

        computed_at = _utc_now_iso()
        diag_signals = fluff_candidates_to_signals(
            candidates,
            flag=active_flag,
            computed_at=computed_at,
            layer="provisional",
            method_ref=clean_ref,
        )

        emitted: list[dict[str, Any]] = []
        for cand, diag in zip(candidates, diag_signals, strict=True):
            sent = sent_by_id[cand.node_id]
            n_qty, n_terms = count_concrete_entities(sent.text)
            word_count = sent.word_count or 0
            concrete_density = round((n_qty + n_terms) / max(word_count, 1), 4)
            observation = (
                "contextual_restatement"
                if "contextual_restatement" in cand.reasons
                else "low_contextual_density"
            )

            lint_non_directive_label(diag.kind)
            lint_non_directive_label(diag.method_ref)
            lint_non_directive_label(diag.layer)
            lint_non_directive_label(observation)
            for reason in cand.reasons:
                lint_non_directive_label(reason)
            for pat in cand.matched_patterns:
                lint_non_directive_label(pat)

            emitted.append(
                {
                    "node_id": diag.node_id,
                    "level": "sentence",
                    "kind": diag.kind,
                    "value": {
                        "observation": observation,
                        "section_id": cand.section_id,
                        "reasons": list(cand.reasons),
                        "matched_patterns": list(cand.matched_patterns),
                        "concrete_density": concrete_density,
                        "word_count": word_count,
                        "entailment_prob": cand.entailment_prob,
                    },
                    "confidence": max(0.0, min(1.0, float(diag.confidence))),
                    "method_ref": diag.method_ref,
                    "layer": diag.layer,
                    "computed_at": diag.computed_at,
                }
            )
        return tuple(emitted)

    return contextual_density_fn


def make_cross_section_consistency_detector(
    *,
    rel_tol: float = 0.005,
    abs_tol: float = 0.0,
    min_context_overlap: float = 0.34,
    min_shared_anchors: int = 1,
    max_pairs_numerical: int = 5000,
    nli_fn: Callable[[str, str], Any] | None = None,
    contradiction_threshold: float = 0.70,
    min_similarity: float = 0.25,
    max_pairs_factual: int = 200,
) -> Callable[[tuple[DirtyNode, ...]], tuple[dict[str, Any], ...]]:
    """Return a pure-CPU D-192 P2 cross-section consistency detector emitting D-198 paired signals."""
    if _is_bool(rel_tol) or not isinstance(rel_tol, (int, float)) or not math.isfinite(float(rel_tol)) or float(rel_tol) < 0.0:
        raise ValueError(f"rel_tol must be a finite number >= 0, got {rel_tol!r}")
    if _is_bool(abs_tol) or not isinstance(abs_tol, (int, float)) or not math.isfinite(float(abs_tol)) or float(abs_tol) < 0.0:
        raise ValueError(f"abs_tol must be a finite number >= 0, got {abs_tol!r}")
    if (
        _is_bool(min_context_overlap)
        or not isinstance(min_context_overlap, (int, float))
        or not math.isfinite(float(min_context_overlap))
        or not (0.0 <= float(min_context_overlap) <= 1.0)
    ):
        raise ValueError(f"min_context_overlap must be in [0, 1], got {min_context_overlap!r}")
    if _is_bool(min_shared_anchors) or not isinstance(min_shared_anchors, int) or min_shared_anchors < 1:
        raise ValueError(f"min_shared_anchors must be an int >= 1, got {min_shared_anchors!r}")
    if _is_bool(max_pairs_numerical) or not isinstance(max_pairs_numerical, int) or max_pairs_numerical < 0:
        raise ValueError(f"max_pairs_numerical must be an int >= 0, got {max_pairs_numerical!r}")
    if nli_fn is not None and not callable(nli_fn):
        raise TypeError("nli_fn must be callable or None")
    if (
        _is_bool(contradiction_threshold)
        or not isinstance(contradiction_threshold, (int, float))
        or not math.isfinite(float(contradiction_threshold))
        or not (0.0 <= float(contradiction_threshold) <= 1.0)
    ):
        raise ValueError(f"contradiction_threshold must be in [0, 1], got {contradiction_threshold!r}")
    if (
        _is_bool(min_similarity)
        or not isinstance(min_similarity, (int, float))
        or not math.isfinite(float(min_similarity))
        or not (0.0 <= float(min_similarity) <= 1.0)
    ):
        raise ValueError(f"min_similarity must be in [0, 1], got {min_similarity!r}")
    if _is_bool(max_pairs_factual) or not isinstance(max_pairs_factual, int) or max_pairs_factual < 0:
        raise ValueError(f"max_pairs_factual must be an int >= 0, got {max_pairs_factual!r}")

    signal_kind = lint_non_directive_label("cross_section_consistency")

    def consistency_fn(nodes: tuple[DirtyNode, ...]) -> tuple[dict[str, Any], ...]:
        if len(nodes) < 2:
            return ()

        grouped: dict[str, list[DirtyNode]] = {}
        text_by_id: dict[str, str] = {}
        for node in nodes:
            stripped = node.text.strip()
            if not stripped:
                continue
            sec_id = _resolve_section_id(node)
            grouped.setdefault(sec_id, []).append(node)
            text_by_id[node.node_id] = stripped

        if len(grouped) < 2:
            return ()

        sentences: list[SectionSentence] = []
        for sec_id, sec_nodes in grouped.items():
            for node in sec_nodes:
                sentences.append(
                    SectionSentence(
                        node_id=node.node_id,
                        section_id=sec_id,
                        section_type=sec_id,
                        text=text_by_id[node.node_id],
                        role="report_finding" if nli_fn is not None else "",
                        marks=(),
                    )
                )

        kwargs: dict[str, Any] = {
            "nli_fn": nli_fn,
            "rel_tol": float(rel_tol),
            "abs_tol": float(abs_tol),
            "min_context_overlap": float(min_context_overlap),
            "min_shared_anchors": min_shared_anchors,
            "max_pairs_numerical": max_pairs_numerical,
            "contradiction_threshold": float(contradiction_threshold),
            "min_similarity": float(min_similarity),
            "max_pairs_factual": max_pairs_factual,
        }
        if nli_fn is not None:
            kwargs["target_section_types"] = tuple(grouped.keys())

        report = check_cross_section_consistency(sentences, **kwargs)
        if not report.numerical_conflicts and not report.factual_contradictions:
            return ()

        computed_at = _utc_now_iso()
        emitted: list[dict[str, Any]] = []

        for conflict in report.numerical_conflicts:
            obs = lint_non_directive_label(conflict.kind)
            mref = lint_non_directive_label(conflict.method_ref)
            layer = lint_non_directive_label(conflict.layer)
            conf = max(0.0, min(1.0, float(conflict.context_overlap)))
            text_a = text_by_id.get(conflict.node_id_a, "")
            text_b = text_by_id.get(conflict.node_id_b, "")
            mention_a = conflict.mention_a.to_payload()
            mention_b = conflict.mention_b.to_payload()
            shared = list(conflict.shared_anchors)

            emitted.append(
                {
                    "node_id": conflict.node_id_a,
                    "level": "sentence",
                    "kind": signal_kind,
                    "value": {
                        "other_node_id": conflict.node_id_b,
                        "section_a": conflict.section_id_a,
                        "section_b": conflict.section_id_b,
                        "self_text": text_a,
                        "other_text": text_b,
                        "observation": obs,
                        "mention_a": mention_a,
                        "mention_b": mention_b,
                        "shared_anchors": shared,
                    },
                    "confidence": conf,
                    "method_ref": mref,
                    "layer": layer,
                    "computed_at": computed_at,
                }
            )
            emitted.append(
                {
                    "node_id": conflict.node_id_b,
                    "level": "sentence",
                    "kind": signal_kind,
                    "value": {
                        "other_node_id": conflict.node_id_a,
                        "section_a": conflict.section_id_b,
                        "section_b": conflict.section_id_a,
                        "self_text": text_b,
                        "other_text": text_a,
                        "observation": obs,
                        "mention_a": mention_b,
                        "mention_b": mention_a,
                        "shared_anchors": shared,
                    },
                    "confidence": conf,
                    "method_ref": mref,
                    "layer": layer,
                    "computed_at": computed_at,
                }
            )

        for contra in report.factual_contradictions:
            obs = lint_non_directive_label("factual_contradiction")
            mref = lint_non_directive_label(contra.method_ref)
            layer = lint_non_directive_label(contra.layer)
            conf = max(0.0, min(1.0, float(contra.contradiction_prob)))
            c_prob = round(float(contra.contradiction_prob), 6)
            sim_val = round(float(contra.similarity), 6)

            emitted.append(
                {
                    "node_id": contra.node_id_a,
                    "level": "sentence",
                    "kind": signal_kind,
                    "value": {
                        "other_node_id": contra.node_id_b,
                        "section_a": contra.section_id_a,
                        "section_b": contra.section_id_b,
                        "self_text": contra.text_a,
                        "other_text": contra.text_b,
                        "observation": obs,
                        "contradiction_prob": c_prob,
                        "similarity": sim_val,
                    },
                    "confidence": conf,
                    "method_ref": mref,
                    "layer": layer,
                    "computed_at": computed_at,
                }
            )
            emitted.append(
                {
                    "node_id": contra.node_id_b,
                    "level": "sentence",
                    "kind": signal_kind,
                    "value": {
                        "other_node_id": contra.node_id_a,
                        "section_a": contra.section_id_b,
                        "section_b": contra.section_id_a,
                        "self_text": contra.text_b,
                        "other_text": contra.text_a,
                        "observation": obs,
                        "contradiction_prob": c_prob,
                        "similarity": sim_val,
                    },
                    "confidence": conf,
                    "method_ref": mref,
                    "layer": layer,
                    "computed_at": computed_at,
                }
            )

        return tuple(emitted)

    return consistency_fn


def load_pacing_envelope(path: str | os.PathLike[str]) -> PacingEnvelope:
    """Load an empirical PacingEnvelope from a local UTF-8 JSON file (offline, I9)."""
    if isinstance(path, str) and not path.strip():
        raise ValueError("pacing envelope path must be non-empty")
    resolved = Path(path)
    raw_text = resolved.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed pacing envelope JSON at {resolved}: {exc}") from exc
    try:
        return PacingEnvelope.from_dict(data)
    except TypeError as exc:
        raise ValueError(f"invalid pacing envelope at {resolved}: {exc}") from exc


def make_section_pacing_detector(
    envelope: PacingEnvelope,
    *,
    low_quantile: float = DEFAULT_LOW_QUANTILE,
    high_quantile: float = DEFAULT_HIGH_QUANTILE,
    min_support: int | None = None,
    section_type_normalizer: Callable[[str], str] | None = None,
    method_ref: str = PACING_METHOD_REF,
) -> Callable[[tuple[DirtyNode, ...]], tuple[dict[str, Any], ...]]:
    """Return a pure-CPU D-192 P1 empirical section pacing detector (I4, I6, I8, D-197, I9)."""
    if not isinstance(envelope, PacingEnvelope):
        raise TypeError(f"envelope must be a PacingEnvelope, got {type(envelope).__name__}")
    if (
        _is_bool(low_quantile)
        or not isinstance(low_quantile, (int, float))
        or not math.isfinite(float(low_quantile))
        or not (0.0 <= float(low_quantile) <= 1.0)
    ):
        raise ValueError(
            f"low_quantile must be a finite number in [0, 1], got {low_quantile!r}"
        )
    if (
        _is_bool(high_quantile)
        or not isinstance(high_quantile, (int, float))
        or not math.isfinite(float(high_quantile))
        or not (0.0 <= float(high_quantile) <= 1.0)
    ):
        raise ValueError(
            f"high_quantile must be a finite number in [0, 1], got {high_quantile!r}"
        )
    lq = float(low_quantile)
    hq = float(high_quantile)
    if not lq < hq:
        raise ValueError(
            f"low_quantile ({lq}) must be strictly less than high_quantile ({hq})"
        )
    if min_support is not None and (
        _is_bool(min_support) or not isinstance(min_support, int) or min_support < 1
    ):
        raise ValueError(f"min_support must be None or an int >= 1, got {min_support!r}")
    if section_type_normalizer is not None and not callable(section_type_normalizer):
        raise TypeError("section_type_normalizer must be callable or None")
    if not isinstance(method_ref, str) or not method_ref.strip():
        raise ValueError(f"method_ref must be a non-empty string, got {method_ref!r}")

    clean_ref = lint_non_directive_label(method_ref.strip())
    normalizer = (
        section_type_normalizer
        if section_type_normalizer is not None
        else normalize_section_type
    )
    active_flag = SignalFlag("section_pacing", ("G-04",), enabled=True)
    observation = lint_non_directive_label("section_pacing_envelope")

    def pacing_fn(nodes: tuple[DirtyNode, ...]) -> tuple[dict[str, Any], ...]:
        if not nodes:
            return ()

        grouped: dict[str, list[DirtyNode]] = {}
        for node in nodes:
            sec_id = _resolve_section_id(node)
            grouped.setdefault(sec_id, []).append(node)

        computed_at = _utc_now_iso()
        emitted: list[dict[str, Any]] = []

        for sec_id, sec_nodes in grouped.items():
            sec_type = normalizer(sec_id)
            profile = SectionProfile(
                doc_id="live",
                section_id=sec_id,
                section_type=sec_type,
                word_count=sum(len(n.text.split()) for n in sec_nodes),
                sentence_count=len(sec_nodes),
                role_counts={},
            )
            hints = assess_section_pacing(
                profile,
                envelope,
                low_quantile=lq,
                high_quantile=hq,
                min_support=min_support,
            )
            if not hints:
                continue

            diag_signals = pacing_hints_to_signals(
                hints,
                flag=active_flag,
                computed_at=computed_at,
                layer="provisional",
                method_ref=clean_ref,
            )
            first_node_id = sec_nodes[0].node_id

            for hint, diag in zip(hints, diag_signals, strict=True):
                lint_non_directive_label(diag.kind)
                lint_non_directive_label(diag.method_ref)
                lint_non_directive_label(diag.layer)
                lint_non_directive_label(observation)
                lint_non_directive_label(hint.metric)
                lint_non_directive_label(hint.direction)
                lint_non_directive_label(hint.message)

                emitted.append(
                    {
                        "node_id": first_node_id,
                        "level": "section",
                        "kind": diag.kind,
                        "value": {
                            "observation": observation,
                            "section_id": hint.section_id,
                            "section_type": hint.section_type,
                            "metric": hint.metric,
                            "direction": hint.direction,
                            "observed": hint.observed,
                            "low_bound": hint.low_bound,
                            "high_bound": hint.high_bound,
                            "low_quantile": hint.low_quantile,
                            "high_quantile": hint.high_quantile,
                            "n_docs": hint.n_docs,
                            "n_sections": hint.n_sections,
                            "message": hint.message,
                        },
                        "confidence": max(0.0, min(1.0, float(diag.confidence))),
                        "method_ref": diag.method_ref,
                        "layer": diag.layer,
                        "computed_at": diag.computed_at,
                    }
                )

        return tuple(emitted)

    return pacing_fn


def _validate_source_fact_spec(raw: Any, index: int) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"source fact at index {index} must be a JSON object")
    fact_id = raw.get("fact_id")
    if not isinstance(fact_id, str) or not fact_id.strip():
        raise ValueError(f"source fact at index {index} must have a non-empty string fact_id")
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"source fact at index {index} must have a non-empty string text")
    source_id = raw.get("source_id", "")
    if source_id is None:
        source_id = ""
    if not isinstance(source_id, str):
        raise ValueError(f"source fact at index {index} has non-string source_id")
    heading = raw.get("heading", "")
    if heading is None:
        heading = ""
    if not isinstance(heading, str):
        raise ValueError(f"source fact at index {index} has non-string heading")
    return {
        "fact_id": fact_id.strip(),
        "text": text.strip(),
        "source_id": source_id.strip(),
        "heading": heading.strip(),
    }


def load_source_facts_specs(path: str | os.PathLike[str]) -> tuple[dict[str, str], ...]:
    """Load source-fact specs from a local UTF-8 JSON file (offline, I9).

    Accepts either a list of ``{fact_id, text, source_id?, heading?}`` objects
    or ``{"facts": [...]}``. Raises ``ValueError`` on malformed input.
    """
    if isinstance(path, str) and not path.strip():
        raise ValueError("source facts path must be non-empty")
    resolved = Path(path)
    raw_text = resolved.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed source facts JSON at {resolved}: {exc}") from exc

    if isinstance(data, Mapping):
        if "facts" not in data or not isinstance(data["facts"], list):
            raise ValueError(
                f"source facts JSON object at {resolved} must contain a 'facts' list"
            )
        entries = data["facts"]
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(
            f"source facts JSON at {resolved} must be a list or {{'facts': [...]}}"
        )

    specs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(entries):
        spec = _validate_source_fact_spec(entry, idx)
        fid = spec["fact_id"]
        if fid in seen_ids:
            raise ValueError(f"duplicate fact_id {fid!r} in {resolved}")
        seen_ids.add(fid)
        specs.append(spec)
    return tuple(specs)


def embed_source_facts(
    fact_specs: Sequence[Mapping[str, Any]],
    embed_fn: Callable[[tuple[DirtyNode, ...]], Sequence[Sequence[float]]],
) -> tuple[SourceFact, ...]:
    """Embed source-fact specs once via ``embed_fn`` into ``SourceFact`` records."""
    if not callable(embed_fn):
        raise TypeError("embed_fn must be callable")
    normalized: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(fact_specs):
        spec = _validate_source_fact_spec(raw, idx)
        fid = spec["fact_id"]
        if fid in seen_ids:
            raise ValueError(f"duplicate fact_id {fid!r}")
        seen_ids.add(fid)
        normalized.append(spec)
    if not normalized:
        return ()

    fact_nodes = tuple(
        DirtyNode(
            node_id=spec["fact_id"],
            text=spec["text"],
            level="sentence",
            section_id=spec["heading"] or spec["source_id"] or None,
            content_hash=node_hash(spec["text"]),
        )
        for spec in normalized
    )
    vectors = embed_fn(fact_nodes)
    if len(vectors) != len(normalized):
        raise ValueError(
            f"embed_fn returned {len(vectors)} vectors for {len(normalized)} source facts"
        )
    facts: list[SourceFact] = []
    for spec, vec in zip(normalized, vectors, strict=True):
        facts.append(
            SourceFact(
                fact_id=spec["fact_id"],
                text=spec["text"],
                vector=vec,
                level="sentence",
                category=spec["heading"] or "note",
                source_ref=spec["source_id"],
            )
        )
    return tuple(facts)


def make_source_coverage_detector(
    source_facts: Sequence[SourceFact],
    *,
    top_k: int = 3,
    similarity_threshold: float = 0.55,
    partial_similarity_threshold: float = 0.35,
    entailment_fn: Callable[[str, str], Any] | None = None,
) -> Callable[[tuple[DirtyNode, ...], Sequence[Sequence[float]]], tuple[dict[str, Any], ...]]:
    """Return a D-192 P3 source-coverage detector reusing batch vectors (I4, I6, I8, D-197, I9)."""
    facts_tuple = tuple(source_facts)
    if not all(isinstance(f, SourceFact) for f in facts_tuple):
        raise TypeError("source_facts must contain SourceFact instances")
    if _is_bool(top_k) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive int, got {top_k!r}")
    if (
        _is_bool(similarity_threshold)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(float(similarity_threshold))
        or not (0.0 <= float(similarity_threshold) <= 1.0)
    ):
        raise ValueError(
            f"similarity_threshold must be a finite number in [0, 1], got {similarity_threshold!r}"
        )
    if (
        _is_bool(partial_similarity_threshold)
        or not isinstance(partial_similarity_threshold, (int, float))
        or not math.isfinite(float(partial_similarity_threshold))
        or not (0.0 <= float(partial_similarity_threshold) <= 1.0)
    ):
        raise ValueError(
            "partial_similarity_threshold must be a finite number in [0, 1], "
            f"got {partial_similarity_threshold!r}"
        )
    sim_thr = float(similarity_threshold)
    part_sim_thr = float(partial_similarity_threshold)
    if part_sim_thr > sim_thr:
        raise ValueError("partial_similarity_threshold must be <= similarity_threshold")
    if entailment_fn is not None and not callable(entailment_fn):
        raise TypeError("entailment_fn must be callable or None")

    signal_kind = lint_non_directive_label("source_coverage")
    expected_layer = "confirmed" if entailment_fn is not None else "provisional"

    def source_coverage_fn(
        nodes: tuple[DirtyNode, ...],
        vectors: Sequence[Sequence[float]],
    ) -> tuple[dict[str, Any], ...]:
        if len(vectors) != len(nodes):
            raise ValueError(
                f"vector count {len(vectors)} does not match node count {len(nodes)}"
            )
        if not nodes or not facts_tuple:
            return ()

        draft_units = tuple(
            DraftUnit(
                node_id=node.node_id,
                section_id=_resolve_section_id(node),
                text=node.text.strip(),
                vector=vec,
                level="sentence",
            )
            for node, vec in zip(nodes, vectors, strict=True)
            if node.text.strip()
        )
        if not draft_units:
            return ()

        report = check_source_coverage(
            facts_tuple,
            draft_units,
            top_k=top_k,
            similarity_threshold=sim_thr,
            partial_similarity_threshold=part_sim_thr,
            entailment_fn=entailment_fn,
        )

        attach_node_id = nodes[0].node_id
        computed_at = _utc_now_iso()
        emitted: list[dict[str, Any]] = []
        for item in report.items:
            if item.observation not in (OBSERVATION_UNADDRESSED, OBSERVATION_PARTIAL):
                continue
            lint_non_directive_label(signal_kind)
            lint_non_directive_label(item.method_ref)
            lint_non_directive_label(expected_layer)
            lint_non_directive_label(item.observation)
            best_match_unit_id = item.top_matches[0].node_id if item.top_matches else None
            emitted.append(
                {
                    "node_id": attach_node_id,
                    "level": "document",
                    "kind": signal_kind,
                    "value": {
                        "observation": item.observation,
                        "fact_id": item.fact_id,
                        "source_id": item.source_ref,
                        "heading": item.category,
                        "best_similarity": round(float(item.best_similarity), 4),
                        "best_match_unit_id": best_match_unit_id,
                    },
                    "confidence": max(0.0, min(1.0, float(item.confidence))),
                    "method_ref": item.method_ref,
                    "layer": expected_layer,
                    "computed_at": computed_at,
                }
            )
        return tuple(emitted)

    return source_coverage_fn


def build_live_analysis_service(
    *,
    onnx_path: str | os.PathLike[str],
    embedder: str = "bge-m3",
    device: str = "cuda",
    host: str = "127.0.0.1",
    port: int = 0,
    redundancy_threshold: float = 0.85,
    redundancy_limit: int = 25,
    redundancy_min_chars: int = 20,
    intra_op_num_threads: int = 1,
    enforce_gates: bool = True,
    signal_flags: Mapping[str, SignalFlag] | None = None,
    visibility: VisibilityPolicy | None = None,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    show_cautious: bool = False,
    max_batch: int = 256,
    embed_fn: Callable[[tuple[DirtyNode, ...]], Any] | None = None,
    classify_fn: Callable[[tuple[DirtyNode, ...], Any], Sequence[Signal]] | None = None,
    redundancy_fn: Callable[[tuple[DirtyNode, ...], Any], Sequence[Signal]] | None = None,
    enable_contextual_density: bool = False,
    enable_cross_section_consistency: bool = False,
    contextual_density_fn: Callable[[tuple[DirtyNode, ...]], Sequence[Mapping[str, Any]]] | None = None,
    consistency_fn: Callable[[tuple[DirtyNode, ...]], Sequence[Mapping[str, Any]]] | None = None,
    enable_section_pacing: bool = False,
    pacing_envelope: PacingEnvelope | None = None,
    pacing_envelope_path: str | os.PathLike[str] | None = None,
    pacing_fn: Callable[[tuple[DirtyNode, ...]], Sequence[Mapping[str, Any]]] | None = None,
    enable_source_coverage: bool = False,
    source_facts: Sequence[SourceFact] | None = None,
    source_facts_path: Path | str | None = None,
    source_coverage_fn: Callable[
        [tuple[DirtyNode, ...], Sequence[Sequence[float]]],
        Iterable[Mapping[str, Any]],
    ]
    | None = None,
    enable_nli: bool = False,
    nli_model: str = DEFAULT_NLI_MODEL_ID,
    nli_fn: Callable[[str, str], Any] | None = None,
    enable_marks: bool = False,
    marks_summary_path: str | os.PathLike[str] | None = None,
    marks_fn: Callable[
        [tuple[DirtyNode, ...], Sequence[Sequence[float]]],
        Iterable[Mapping[str, Any]],
    ]
    | None = None,
) -> tuple[AnalysisService, TwoLayerAnalysisHandler]:
    """Create a loopback-only live AnalysisService wired to ONNX + BGE-M3/stub + RD-01."""
    if host != "127.0.0.1":
        raise NetworkGuardError(
            f"live analysis server is loopback-only (I9); refused host={host!r} (expected '127.0.0.1')"
        )
    if type(enable_contextual_density) is not bool:
        raise ValueError(
            f"enable_contextual_density must be a bool, got {enable_contextual_density!r}"
        )
    if type(enable_cross_section_consistency) is not bool:
        raise ValueError(
            "enable_cross_section_consistency must be a bool, "
            f"got {enable_cross_section_consistency!r}"
        )
    if type(enable_section_pacing) is not bool:
        raise ValueError(
            f"enable_section_pacing must be a bool, got {enable_section_pacing!r}"
        )
    if type(enable_source_coverage) is not bool:
        raise ValueError(
            f"enable_source_coverage must be a bool, got {enable_source_coverage!r}"
        )
    if type(enable_nli) is not bool:
        raise ValueError(f"enable_nli must be a bool, got {enable_nli!r}")
    if not _is_bool(enable_marks):
        raise ValueError(f"enable_marks must be a bool, got {enable_marks!r}")
    enable_marks = bool(enable_marks)
    if not isinstance(nli_model, str) or not nli_model.strip():
        raise ValueError(f"nli_model must be a non-empty string, got {nli_model!r}")
    if nli_fn is not None and not callable(nli_fn):
        raise TypeError("nli_fn must be callable or None")
    if contextual_density_fn is not None and not callable(contextual_density_fn):
        raise TypeError("contextual_density_fn must be callable or None")
    if consistency_fn is not None and not callable(consistency_fn):
        raise TypeError("consistency_fn must be callable or None")
    if pacing_fn is not None and not callable(pacing_fn):
        raise TypeError("pacing_fn must be callable or None")
    if source_coverage_fn is not None and not callable(source_coverage_fn):
        raise TypeError("source_coverage_fn must be callable or None")
    if marks_fn is not None and not callable(marks_fn):
        raise TypeError("marks_fn must be callable or None")
    if enable_marks:
        if marks_fn is None and marks_summary_path is None:
            raise ValueError(
                "enable_marks=True requires marks_summary_path or marks_fn"
            )
        if (
            marks_fn is None
            and isinstance(marks_summary_path, str)
            and not marks_summary_path.strip()
        ):
            raise ValueError("marks_summary_path must be non-empty")
    if enable_section_pacing:
        if pacing_envelope is not None and pacing_envelope_path is not None:
            raise ValueError(
                "provide at most one of pacing_envelope or pacing_envelope_path"
            )
        if (
            pacing_fn is None
            and pacing_envelope is None
            and pacing_envelope_path is None
        ):
            raise ValueError(
                "enable_section_pacing=True requires pacing_fn, "
                "pacing_envelope, or pacing_envelope_path"
            )
    if enable_source_coverage:
        if source_facts is not None and source_facts_path is not None:
            raise ValueError(
                "provide at most one of source_facts or source_facts_path"
            )
        if (
            source_coverage_fn is None
            and source_facts is None
            and source_facts_path is None
        ):
            raise ValueError(
                "enable_source_coverage=True requires source_coverage_fn, "
                "source_facts, or source_facts_path"
            )

    resolved_classify = (
        classify_fn
        if classify_fn is not None
        else make_onnx_move_classifier(onnx_path, intra_op_num_threads=intra_op_num_threads)
    )
    resolved_redundancy = (
        redundancy_fn
        if redundancy_fn is not None
        else make_objective_redundancy_detector(
            threshold=redundancy_threshold,
            limit=redundancy_limit,
            min_chars=redundancy_min_chars,
        )
    )

    if embed_fn is not None:
        resolved_embed = embed_fn
    elif embedder == "bge-m3":
        resolved_embed = make_bge_m3_embedder(
            model_id=DEFAULT_BGE_M3_MODEL_ID,
            device=device,
            local_files_only=True,
        )
    elif embedder == "hash-stub":
        stub_dim = int(getattr(resolved_classify, "onnx_dim", 1024))
        resolved_embed = make_hash_stub_embedder(dim=stub_dim)
    else:
        raise ValueError(f"unsupported embedder {embedder!r}; expected 'bge-m3' or 'hash-stub'")

    if (
        not enable_contextual_density
        and not enable_cross_section_consistency
        and not enable_section_pacing
        and not enable_source_coverage
        and not enable_marks
    ):
        return create_analysis_service(
            embed_fn=resolved_embed,
            classify_fn=resolved_classify,
            redundancy_fn=resolved_redundancy,
            signal_flags=signal_flags,
            enforce_gates=enforce_gates,
            visibility=visibility,
            results_dir=results_dir,
            show_cautious=show_cautious,
            host=host,
            port=port,
            max_batch=max_batch,
        )

    resolved_nli: Callable[[str, str], Any] | None = None
    needs_nli_detector = (
        (enable_contextual_density and contextual_density_fn is None)
        or (enable_cross_section_consistency and consistency_fn is None)
        or (enable_source_coverage and source_coverage_fn is None)
    )
    if enable_nli and needs_nli_detector:
        if nli_fn is not None:
            resolved_nli = nli_fn
        else:
            resolved_nli, _ = load_local_nli_scorer(nli_model)

    density_entailment_fn = (
        _adapt_nli_for_contextual_density(resolved_nli)
        if resolved_nli is not None
        else None
    )
    shared_entailment_result_fn = (
        _adapt_nli_for_entailment_result(resolved_nli)
        if resolved_nli is not None
        else None
    )

    resolved_density = (
        (
            contextual_density_fn
            if contextual_density_fn is not None
            else make_contextual_density_detector(entailment_fn=density_entailment_fn)
        )
        if enable_contextual_density
        else None
    )
    resolved_consistency = (
        (
            consistency_fn
            if consistency_fn is not None
            else make_cross_section_consistency_detector(nli_fn=shared_entailment_result_fn)
        )
        if enable_cross_section_consistency
        else None
    )
    resolved_pacing = None
    if enable_section_pacing:
        if pacing_fn is not None:
            resolved_pacing = pacing_fn
        elif pacing_envelope is not None:
            resolved_pacing = make_section_pacing_detector(pacing_envelope)
        else:
            assert pacing_envelope_path is not None
            resolved_pacing = make_section_pacing_detector(
                load_pacing_envelope(pacing_envelope_path)
            )
    resolved_source_coverage = None
    if enable_source_coverage:
        if source_coverage_fn is not None:
            resolved_source_coverage = source_coverage_fn
        elif source_facts is not None:
            resolved_source_coverage = make_source_coverage_detector(
                source_facts,
                entailment_fn=shared_entailment_result_fn,
            )
        else:
            assert source_facts_path is not None
            specs = load_source_facts_specs(source_facts_path)
            embedded_facts = embed_source_facts(specs, resolved_embed)
            resolved_source_coverage = make_source_coverage_detector(
                embedded_facts,
                entailment_fn=shared_entailment_result_fn,
            )

    resolved_marks = None
    if enable_marks:
        if marks_fn is not None:
            resolved_marks = marks_fn
        else:
            assert marks_summary_path is not None
            loaded_mark_heads = load_mark_onnx_heads(
                marks_summary_path,
                intra_op_num_threads=intra_op_num_threads,
            )
            resolved_marks = make_marks_onnx_detector(loaded_mark_heads)

    needs_embed_capture = (resolved_source_coverage is not None) or (resolved_marks is not None)
    embed_capture = threading.local()
    if needs_embed_capture:
        def handler_embed(nodes: tuple[DirtyNode, ...]) -> Any:
            vecs = resolved_embed(nodes)
            embed_capture.last_nodes = nodes
            embed_capture.last_vectors = vecs
            return vecs
    else:
        handler_embed = resolved_embed

    handler = TwoLayerAnalysisHandler(
        embed_fn=handler_embed,
        classify_fn=resolved_classify,
        redundancy_fn=resolved_redundancy,
        signal_flags=signal_flags,
        enforce_gates=enforce_gates,
        visibility=visibility,
        results_dir=results_dir,
        show_cautious=show_cautious,
    )

    def wrapped_handler(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if needs_embed_capture:
            embed_capture.last_nodes = None
            embed_capture.last_vectors = None
        try:
            base_outputs = handler(items)
            if not base_outputs:
                return base_outputs
            nodes = tuple(
                DirtyNode(
                    node_id=item["id"],
                    text=item["text"],
                    level=item.get("level") or "sentence",
                    section_id=item.get("section_id"),
                    content_hash=node_hash(item["text"]),
                )
                for item in items
            )
            extra_by_node: dict[str, list[dict[str, Any]]] = {}
            if resolved_density is not None:
                for sig in resolved_density(nodes):
                    sig_dict = dict(sig)
                    extra_by_node.setdefault(sig_dict["node_id"], []).append(sig_dict)
            if resolved_consistency is not None:
                for sig in resolved_consistency(nodes):
                    sig_dict = dict(sig)
                    extra_by_node.setdefault(sig_dict["node_id"], []).append(sig_dict)
            if resolved_pacing is not None:
                for sig in resolved_pacing(nodes):
                    sig_dict = dict(sig)
                    extra_by_node.setdefault(sig_dict["node_id"], []).append(sig_dict)
            shared_nodes = None
            shared_vectors = None
            if needs_embed_capture:
                cap_nodes = getattr(embed_capture, "last_nodes", None)
                cap_vectors = getattr(embed_capture, "last_vectors", None)
                if (
                    cap_nodes is None
                    or cap_vectors is None
                    or len(cap_nodes) != len(nodes)
                ):
                    cap_nodes = nodes
                    cap_vectors = resolved_embed(nodes)
                shared_nodes = cap_nodes
                shared_vectors = cap_vectors
            if resolved_source_coverage is not None:
                assert shared_nodes is not None and shared_vectors is not None
                for sig in resolved_source_coverage(shared_nodes, shared_vectors):
                    sig_dict = dict(sig)
                    extra_by_node.setdefault(sig_dict["node_id"], []).append(sig_dict)
            if resolved_marks is not None:
                assert shared_nodes is not None and shared_vectors is not None
                for sig in resolved_marks(shared_nodes, shared_vectors):
                    sig_dict = dict(sig)
                    extra_by_node.setdefault(sig_dict["node_id"], []).append(sig_dict)
            if not extra_by_node:
                return base_outputs
            merged: list[dict[str, Any]] = []
            for entry in base_outputs:
                extras = extra_by_node.get(entry["node_id"])
                if extras:
                    merged.append({**entry, "signals": [*entry["signals"], *extras]})
                else:
                    merged.append(entry)
            return merged
        finally:
            if needs_embed_capture:
                embed_capture.last_nodes = None
                embed_capture.last_vectors = None

    try:
        service = AnalysisService(
            wrapped_handler,
            host=host,
            port=port,
            max_batch=max_batch,
        )
    except BaseException:
        handler.shutdown()
        raise
    return service, handler


def _post_loopback_batch(host: str, port: int, items: Sequence[Mapping[str, Any]]) -> tuple[int, dict[str, Any]]:
    body = json.dumps({"items": list(items)}).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=120.0)
    try:
        conn.request(
            "POST",
            "/v1/batch",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def _summarize_ms(samples: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _verify_batch_response(
    status: int,
    payload: Mapping[str, Any],
    expected_ids: Sequence[str],
    repeat_pair: tuple[str, str],
    *,
    enable_contextual_density: bool = False,
    enable_cross_section_consistency: bool = False,
    enable_section_pacing: bool = False,
    pacing_envelope: PacingEnvelope | None = None,
    enable_source_coverage: bool = False,
    enable_nli: bool = False,
    enable_marks: bool = False,
    single_embed_call_per_request: bool | None = None,
) -> dict[str, Any]:
    if status != 200:
        raise RuntimeError(f"expected HTTP 200 from /v1/batch, got {status}: {payload!r}")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != len(expected_ids):
        raise RuntimeError("invalid /v1/batch results length")

    by_id: dict[str, list[dict[str, Any]]] = {}
    all_kinds: set[str] = set()
    cd_signals: list[dict[str, Any]] = []
    csc_signals: list[dict[str, Any]] = []
    sp_signals: list[dict[str, Any]] = []
    sc_signals: list[dict[str, Any]] = []
    mark_signals: list[dict[str, Any]] = []
    i4_ok = True
    i8_clean = True
    total_signals = 0

    for entry in results:
        nid = entry.get("id")
        inner = entry.get("result", {})
        sigs = inner.get("signals", [])
        by_id[nid] = sigs
        for sig in sigs:
            total_signals += 1
            kind = sig.get("kind")
            if isinstance(kind, str):
                all_kinds.add(kind)
            if kind == "contextual_density":
                cd_signals.append(sig)
            elif kind == "cross_section_consistency":
                csc_signals.append(sig)
            elif kind == "section_pacing":
                sp_signals.append(sig)
            elif kind == "source_coverage":
                sc_signals.append(sig)
            elif kind == "mark":
                mark_signals.append(sig)
            conf = sig.get("confidence")
            mref = sig.get("method_ref")
            layer = sig.get("layer")
            if (
                _is_bool(conf)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
                or not (0.0 <= float(conf) <= 1.0)
                or not isinstance(mref, str)
                or not mref.strip()
                or layer not in ("provisional", "confirmed")
            ):
                i4_ok = False
            sig_blob = json.dumps(sig).lower()
            if any(word in sig_blob for word in BANNED_WORDS):
                i8_clean = False

    a_id, b_id = repeat_pair
    a_others = {
        s.get("value", {}).get("other_node_id")
        for s in by_id.get(a_id, [])
        if s.get("kind") == "redundancy" and isinstance(s.get("value"), dict)
    }
    b_others = {
        s.get("value", {}).get("other_node_id")
        for s in by_id.get(b_id, [])
        if s.get("kind") == "redundancy" and isinstance(s.get("value"), dict)
    }
    repeat_emitted = (b_id in a_others) and (a_id in b_others)
    move_gated_off = "move" not in all_kinds

    if not i4_ok:
        raise RuntimeError("I4 verification failed: signal missing valid confidence/method_ref/layer")
    if not i8_clean:
        raise RuntimeError("I8 verification failed: banned word found in signal payload")
    if not repeat_emitted:
        raise RuntimeError(
            f"G-04 verification failed: expected paired redundancy signals for {repeat_pair}"
        )
    if not move_gated_off:
        raise RuntimeError("I6 verification failed: move signal emitted while G-01 is pending")
    if not enable_contextual_density and cd_signals:
        raise RuntimeError("I6 verification failed: contextual_density emitted while disabled")
    if not enable_cross_section_consistency and csc_signals:
        raise RuntimeError("I6 verification failed: cross_section_consistency emitted while disabled")
    if not enable_section_pacing and sp_signals:
        raise RuntimeError("I6 verification failed: section_pacing emitted while disabled")
    if not enable_source_coverage and sc_signals:
        raise RuntimeError("I6 verification failed: source_coverage emitted while disabled")
    if not enable_marks and mark_signals:
        raise RuntimeError("I6 verification failed: mark emitted while disabled")

    verification: dict[str, Any] = {
        "http_status": status,
        "batch_size": len(results),
        "total_signals_per_request": total_signals,
        "emitted_kinds": sorted(all_kinds),
        "redundancy_emitted_for_repeat_pair": repeat_emitted,
        "move_gated_off_under_i6": move_gated_off,
        "i4_fields_valid": i4_ok,
        "i8_clean": i8_clean,
    }

    if enable_contextual_density:
        if not cd_signals:
            raise RuntimeError("D-192 P1 verification failed: expected contextual_density signals")
        for sig in cd_signals:
            if sig.get("layer") != "provisional":
                raise RuntimeError(
                    f"D-192 P1 verification failed: expected provisional layer, got {sig.get('layer')!r}"
                )
            val = sig.get("value")
            if not isinstance(val, dict):
                raise RuntimeError("D-192 P1 verification failed: signal value must be a dict")
            lint_non_directive_label(str(sig.get("kind", "")))
            lint_non_directive_label(str(sig.get("method_ref", "")))
            lint_non_directive_label(str(sig.get("layer", "")))
            lint_non_directive_label(str(val.get("observation", "")))
            for reason in val.get("reasons", ()):
                lint_non_directive_label(str(reason))
            for pat in val.get("matched_patterns", ()):
                lint_non_directive_label(str(pat))
        verification["contextual_density_emitted"] = True
        verification["contextual_density_count"] = len(cd_signals)
        verification["contextual_density_d197_clean"] = True

    if enable_cross_section_consistency:
        if len(csc_signals) < 2:
            raise RuntimeError(
                "D-192 P2 verification failed: expected paired cross_section_consistency signals"
            )
        required_str_fields = (
            "other_node_id",
            "section_a",
            "section_b",
            "self_text",
            "other_text",
            "observation",
        )
        pair_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        for sig in csc_signals:
            val = sig.get("value")
            if not isinstance(val, dict):
                raise RuntimeError("D-192 P2 verification failed: signal value must be a dict")
            for field in required_str_fields:
                field_val = val.get(field)
                if not isinstance(field_val, str) or not field_val.strip():
                    raise RuntimeError(
                        f"D-198 verification failed: missing or empty {field!r} in consistency payload"
                    )
            lint_non_directive_label(str(sig.get("kind", "")))
            lint_non_directive_label(str(sig.get("method_ref", "")))
            lint_non_directive_label(str(sig.get("layer", "")))
            lint_non_directive_label(val["observation"])
            pair_map[(str(sig.get("node_id", "")), val["other_node_id"], val["observation"])] = val
        for (src_id, dst_id, obs_key), val_a in pair_map.items():
            val_b = pair_map.get((dst_id, src_id, obs_key))
            if (
                val_b is None
                or val_a["section_a"] != val_b["section_b"]
                or val_a["section_b"] != val_b["section_a"]
                or val_a["self_text"] != val_b["other_text"]
                or val_a["other_text"] != val_b["self_text"]
            ):
                raise RuntimeError(
                    f"D-198 verification failed: asymmetric consistency pair ({src_id!r}, {dst_id!r})"
                )
        verification["cross_section_consistency_emitted"] = True
        verification["cross_section_consistency_count"] = len(csc_signals)
        verification["cross_section_consistency_d198_symmetric"] = True
        verification["cross_section_consistency_d197_clean"] = True

    if enable_section_pacing:
        if not sp_signals:
            raise RuntimeError("D-192 P1 verification failed: expected section_pacing signals")
        all_length_only = True
        for sig in sp_signals:
            if sig.get("level") != "section":
                raise RuntimeError(
                    f"D-192 P1 verification failed: expected section level, got {sig.get('level')!r}"
                )
            if sig.get("layer") != "provisional":
                raise RuntimeError(
                    f"D-192 P1 verification failed: expected provisional layer, got {sig.get('layer')!r}"
                )
            val = sig.get("value")
            if not isinstance(val, dict):
                raise RuntimeError("D-192 P1 verification failed: section_pacing value must be a dict")
            lint_non_directive_label(str(sig.get("kind", "")))
            lint_non_directive_label(str(sig.get("method_ref", "")))
            lint_non_directive_label(str(sig.get("layer", "")))
            lint_non_directive_label(str(val.get("observation", "")))
            lint_non_directive_label(str(val.get("metric", "")))
            lint_non_directive_label(str(val.get("direction", "")))
            lint_non_directive_label(str(val.get("message", "")))
            if val.get("metric") not in ("word_count", "sentence_count"):
                all_length_only = False
        envelope_has_empty_role_shares = pacing_envelope is None or all(
            not sec.role_shares for sec in pacing_envelope.sections.values()
        )
        if envelope_has_empty_role_shares and not all_length_only:
            raise RuntimeError(
                "D-192 P1 verification failed: unexpected role_share hint for length-only envelope"
            )
        verification["section_pacing_emitted"] = True
        verification["section_pacing_count"] = len(sp_signals)
        verification["section_pacing_d197_clean"] = True
        verification["section_pacing_zero_role_share_hints"] = all_length_only

    if enable_source_coverage:
        if len(sc_signals) < 1:
            raise RuntimeError("D-192 P3 verification failed: expected source_coverage signals")
        expected_sc_layer = "confirmed" if enable_nli else "provisional"
        for sig in sc_signals:
            if sig.get("level") != "document":
                raise RuntimeError(
                    f"D-192 P3 verification failed: expected document level, got {sig.get('level')!r}"
                )
            if sig.get("layer") != expected_sc_layer:
                raise RuntimeError(
                    f"D-192 P3 verification failed: expected layer={expected_sc_layer!r}, "
                    f"got {sig.get('layer')!r}"
                )
            val = sig.get("value")
            if not isinstance(val, dict):
                raise RuntimeError("D-192 P3 verification failed: source_coverage value must be a dict")
            obs = val.get("observation")
            if obs not in (OBSERVATION_UNADDRESSED, OBSERVATION_PARTIAL):
                raise RuntimeError(
                    f"D-192 P3 verification failed: unexpected observation {obs!r}"
                )
            lint_non_directive_label(str(sig.get("kind", "")))
            lint_non_directive_label(str(sig.get("method_ref", "")))
            lint_non_directive_label(str(sig.get("layer", "")))
            lint_non_directive_label(str(obs))
        verification["source_coverage_emitted"] = True
        verification["source_coverage_count"] = len(sc_signals)
        verification["source_coverage_d197_clean"] = True
        if enable_nli:
            verification["source_coverage_confirmed_layer"] = True

    if enable_marks:
        marks_i4_ok = True
        for sig in mark_signals:
            if sig.get("level") != "sentence":
                raise RuntimeError(
                    f"G-04 mark verification failed: expected sentence level, got {sig.get('level')!r}"
                )
            if sig.get("layer") != "provisional":
                raise RuntimeError(
                    f"G-04 mark verification failed: expected provisional layer, got {sig.get('layer')!r}"
                )
            val = sig.get("value")
            if not isinstance(val, dict):
                raise RuntimeError("G-04 mark verification failed: signal value must be a dict")
            mark_name = val.get("mark")
            if not isinstance(mark_name, str) or not mark_name.strip():
                raise RuntimeError("G-04 mark verification failed: missing mark name")
            if val.get("present") is not True:
                raise RuntimeError("G-04 mark verification failed: present must be True")
            prob = val.get("prob")
            thr = val.get("threshold")
            if (
                _is_bool(prob)
                or not isinstance(prob, (int, float))
                or not (0.0 <= float(prob) <= 1.0)
                or _is_bool(thr)
                or not isinstance(thr, (int, float))
                or not (0.0 < float(thr) < 1.0)
                or float(prob) < float(thr)
            ):
                raise RuntimeError(
                    f"G-04 mark verification failed: invalid prob/threshold ({prob!r}, {thr!r})"
                )
            model_kind = val.get("model_kind")
            active_source = val.get("active_source")
            if not isinstance(model_kind, str) or not model_kind.strip():
                raise RuntimeError("G-04 mark verification failed: missing model_kind")
            if active_source not in ("candidate", "baseline"):
                raise RuntimeError(
                    f"G-04 mark verification failed: unexpected active_source {active_source!r}"
                )
            conf = sig.get("confidence")
            mref = sig.get("method_ref")
            if (
                _is_bool(conf)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
                or not (0.0 <= float(conf) <= 1.0)
                or not isinstance(mref, str)
                or not mref.strip()
            ):
                marks_i4_ok = False
            lint_non_directive_label(str(sig.get("kind", "")))
            lint_non_directive_label(str(sig.get("method_ref", "")))
            lint_non_directive_label(str(sig.get("layer", "")))
            lint_non_directive_label(mark_name)
            lint_non_directive_label(model_kind)
            lint_non_directive_label(active_source)
        if not marks_i4_ok:
            raise RuntimeError("I4 verification failed on mark signal")
        verification["marks_emitted"] = len(mark_signals) > 0
        verification["marks_count"] = len(mark_signals)
        verification["marks_d197_clean"] = True
        verification["marks_i4_valid"] = marks_i4_ok

    if single_embed_call_per_request is not None:
        verification["single_embed_call_per_request"] = bool(single_embed_call_per_request)

    verification["i4_all_valid"] = bool(
        i4_ok and (verification.get("marks_i4_valid", True) if enable_marks else True)
    )
    verification["i8_d197_all_clean"] = bool(i8_clean)
    verification["d198_all_symmetric"] = bool(
        repeat_emitted
        and (
            verification.get("cross_section_consistency_d198_symmetric", False)
            if enable_cross_section_consistency
            else True
        )
    )

    return verification


def run_benchmark(
    *,
    onnx_path: Path | str,
    out_path: Path | str,
    embedder: str = "bge-m3",
    device: str = "cuda",
    warmup: int = 5,
    repeats: int = 20,
    redundancy_threshold: float = 0.85,
    intra_op_num_threads: int = 1,
    enable_contextual_density: bool = False,
    enable_cross_section_consistency: bool = False,
    enable_section_pacing: bool = False,
    pacing_envelope_path: Path | str | None = None,
    enable_source_coverage: bool = False,
    source_facts_path: Path | str | None = None,
    enable_nli: bool = False,
    nli_model: str = DEFAULT_NLI_MODEL_ID,
    nli_fn: Callable[[str, str], Any] | None = None,
    enable_marks: bool = False,
    marks_summary_path: Path | str | None = None,
    marks_fn: Callable[
        [tuple[DirtyNode, ...], Sequence[Sequence[float]]],
        Iterable[Mapping[str, Any]],
    ]
    | None = None,
    scale_sentences: int | None = None,
) -> dict[str, Any]:
    """Run an end-to-end loopback HTTP /v1/batch smoke and warm latency benchmark."""
    safe_out = validate_safe_out_path(out_path)
    if _is_bool(warmup) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be an int >= 0, got {warmup!r}")
    if _is_bool(repeats) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be an int >= 1, got {repeats!r}")
    scaled_items: tuple[dict[str, object], ...] | None = None
    if scale_sentences is not None:
        scaled_items = build_scaled_bench_items(scale_sentences)
    if type(enable_contextual_density) is not bool:
        raise ValueError(
            f"enable_contextual_density must be a bool, got {enable_contextual_density!r}"
        )
    if type(enable_cross_section_consistency) is not bool:
        raise ValueError(
            "enable_cross_section_consistency must be a bool, "
            f"got {enable_cross_section_consistency!r}"
        )
    if type(enable_section_pacing) is not bool:
        raise ValueError(
            f"enable_section_pacing must be a bool, got {enable_section_pacing!r}"
        )
    if type(enable_source_coverage) is not bool:
        raise ValueError(
            f"enable_source_coverage must be a bool, got {enable_source_coverage!r}"
        )
    if type(enable_nli) is not bool:
        raise ValueError(f"enable_nli must be a bool, got {enable_nli!r}")
    if not _is_bool(enable_marks):
        raise ValueError(f"enable_marks must be a bool, got {enable_marks!r}")
    enable_marks = bool(enable_marks)
    if not isinstance(nli_model, str) or not nli_model.strip():
        raise ValueError(f"nli_model must be a non-empty string, got {nli_model!r}")
    if nli_fn is not None and not callable(nli_fn):
        raise TypeError("nli_fn must be callable or None")
    if marks_fn is not None and not callable(marks_fn):
        raise TypeError("marks_fn must be callable or None")

    envelope: PacingEnvelope | None = None
    base_pacing = None
    if enable_section_pacing:
        if pacing_envelope_path is None or (
            isinstance(pacing_envelope_path, str) and not pacing_envelope_path.strip()
        ):
            raise ValueError(
                "enable_section_pacing=True requires a non-empty pacing_envelope_path"
            )
        envelope = load_pacing_envelope(pacing_envelope_path)
        base_pacing = make_section_pacing_detector(envelope)

    fact_specs: tuple[dict[str, str], ...] | None = None
    if enable_source_coverage:
        if source_facts_path is not None:
            if isinstance(source_facts_path, str) and not source_facts_path.strip():
                raise ValueError("source_facts_path must be non-empty when provided")
            fact_specs = load_source_facts_specs(source_facts_path)
        else:
            fact_specs = SYNTHETIC_D192_SOURCE_FACTS

    base_classify = make_onnx_move_classifier(onnx_path, intra_op_num_threads=intra_op_num_threads)
    base_redundancy = make_objective_redundancy_detector(threshold=redundancy_threshold)
    if embedder == "bge-m3":
        base_embed = make_bge_m3_embedder(
            model_id=DEFAULT_BGE_M3_MODEL_ID,
            device=device,
            local_files_only=True,
        )
    elif embedder == "hash-stub":
        base_embed = make_hash_stub_embedder(dim=int(getattr(base_classify, "onnx_dim", 1024)))
    else:
        raise ValueError(f"unsupported embedder {embedder!r}; expected 'bge-m3' or 'hash-stub'")

    resolved_nli: Callable[[str, str], Any] | None = None
    nli_load_s = 0.0
    if enable_nli:
        if nli_fn is not None:
            resolved_nli = nli_fn
            nli_load_s = float(getattr(nli_fn, "load_s", 0.0))
        else:
            resolved_nli, nli_stats = load_local_nli_scorer(nli_model)
            nli_load_s = float(nli_stats.get("load_s", 0.0))

    density_entailment_fn = (
        _adapt_nli_for_contextual_density(resolved_nli)
        if resolved_nli is not None
        else None
    )
    shared_entailment_result_fn = (
        _adapt_nli_for_entailment_result(resolved_nli)
        if resolved_nli is not None
        else None
    )

    base_density = (
        make_contextual_density_detector(entailment_fn=density_entailment_fn)
        if enable_contextual_density
        else None
    )
    base_consistency = (
        make_cross_section_consistency_detector(nli_fn=shared_entailment_result_fn)
        if enable_cross_section_consistency
        else None
    )

    embedded_source_facts: tuple[SourceFact, ...] | None = None
    base_source_coverage = None
    if enable_source_coverage:
        assert fact_specs is not None
        embedded_source_facts = embed_source_facts(fact_specs, base_embed)
        base_source_coverage = make_source_coverage_detector(
            embedded_source_facts,
            entailment_fn=shared_entailment_result_fn,
        )

    base_marks = None
    marks_head_count = 0
    if enable_marks:
        if marks_fn is not None:
            base_marks = marks_fn
            marks_head_count = int(getattr(marks_fn, "head_count", 0))
        else:
            if marks_summary_path is None or (
                isinstance(marks_summary_path, str) and not marks_summary_path.strip()
            ):
                raise ValueError(
                    "enable_marks=True requires a non-empty marks_summary_path or marks_fn"
                )
            loaded_mark_heads = load_mark_onnx_heads(
                marks_summary_path,
                intra_op_num_threads=intra_op_num_threads,
            )
            marks_head_count = len(loaded_mark_heads)
            base_marks = make_marks_onnx_detector(loaded_mark_heads)

    stage_state: dict[str, float] = {
        "embed_ms": 0.0,
        "classify_ms": 0.0,
        "redundancy_ms": 0.0,
        "contextual_density_ms": 0.0,
        "cross_section_consistency_ms": 0.0,
        "section_pacing_ms": 0.0,
        "source_coverage_ms": 0.0,
        "marks_ms": 0.0,
    }
    embed_call_tracker = {"count": 0}

    def timed_embed(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
        embed_call_tracker["count"] += 1
        t0 = time.perf_counter()
        out = base_embed(nodes)
        stage_state["embed_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def timed_classify(nodes: tuple[DirtyNode, ...], embs: Any) -> tuple[Signal, ...]:
        t0 = time.perf_counter()
        out = base_classify(nodes, embs)
        stage_state["classify_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def timed_redundancy(nodes: tuple[DirtyNode, ...], embs: Any) -> tuple[Signal, ...]:
        t0 = time.perf_counter()
        out = base_redundancy(nodes, embs)
        stage_state["redundancy_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    timed_density = None
    if base_density is not None:
        def timed_density(nodes: tuple[DirtyNode, ...]) -> tuple[dict[str, Any], ...]:
            t0 = time.perf_counter()
            out = base_density(nodes)
            stage_state["contextual_density_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

    timed_consistency = None
    if base_consistency is not None:
        def timed_consistency(nodes: tuple[DirtyNode, ...]) -> tuple[dict[str, Any], ...]:
            t0 = time.perf_counter()
            out = base_consistency(nodes)
            stage_state["cross_section_consistency_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

    timed_pacing = None
    if base_pacing is not None:
        def timed_pacing(nodes: tuple[DirtyNode, ...]) -> tuple[dict[str, Any], ...]:
            t0 = time.perf_counter()
            out = base_pacing(nodes)
            stage_state["section_pacing_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

    timed_source_coverage = None
    if base_source_coverage is not None:
        def timed_source_coverage(
            nodes: tuple[DirtyNode, ...],
            vectors: Sequence[Sequence[float]],
        ) -> tuple[dict[str, Any], ...]:
            t0 = time.perf_counter()
            out = base_source_coverage(nodes, vectors)
            stage_state["source_coverage_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

    timed_marks = None
    if base_marks is not None:
        def timed_marks(
            nodes: tuple[DirtyNode, ...],
            vectors: Sequence[Sequence[float]],
        ) -> tuple[dict[str, Any], ...]:
            t0 = time.perf_counter()
            out = tuple(base_marks(nodes, vectors))
            stage_state["marks_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

    if scaled_items is not None:
        items = [
            {
                "id": str(it["id"]),
                "text": str(it["text"]),
                "hash": str(it["hash"]),
            }
            for it in scaled_items
        ]
        expected_ids = [str(it["id"]) for it in scaled_items]
        expected_id_set = set(expected_ids)
        repeat_pair = SCALED_BENCH_PRIMARY_REPEAT_PAIR
        synthetic_sections = len({str(it["section_id"]) for it in scaled_items})
        synthetic_repeat_pairs = (
            2 if ("methods::s3" in expected_id_set and "conclusion::s2" in expected_id_set) else 1
        )
    else:
        use_d192_fixture = (
            enable_contextual_density
            or enable_cross_section_consistency
            or enable_section_pacing
            or enable_source_coverage
        )
        bench_items = SYNTHETIC_D192_BENCH_ITEMS if use_d192_fixture else SYNTHETIC_BENCH_ITEMS
        repeat_pair = SYNTHETIC_D192_REPEAT_PAIR if use_d192_fixture else SYNTHETIC_REPEAT_PAIR
        items = [
            {"id": nid, "text": txt, "hash": node_hash(txt)}
            for nid, txt in bench_items
        ]
        expected_ids = [nid for nid, _ in bench_items]
        synthetic_sections = 3
        synthetic_repeat_pairs = 1

    service, handler = build_live_analysis_service(
        onnx_path=onnx_path,
        embedder=embedder,
        device=device,
        host="127.0.0.1",
        port=0,
        redundancy_threshold=redundancy_threshold,
        intra_op_num_threads=intra_op_num_threads,
        enforce_gates=True,
        max_batch=max(256, len(items)),
        embed_fn=timed_embed,
        classify_fn=timed_classify,
        redundancy_fn=timed_redundancy,
        enable_contextual_density=enable_contextual_density,
        enable_cross_section_consistency=enable_cross_section_consistency,
        contextual_density_fn=timed_density,
        consistency_fn=timed_consistency,
        enable_section_pacing=enable_section_pacing,
        pacing_envelope=envelope,
        pacing_fn=timed_pacing,
        enable_source_coverage=enable_source_coverage,
        source_facts=embedded_source_facts,
        source_coverage_fn=timed_source_coverage,
        enable_nli=enable_nli,
        nli_model=nli_model,
        nli_fn=resolved_nli,
        enable_marks=enable_marks,
        marks_summary_path=marks_summary_path,
        marks_fn=timed_marks,
    )

    e2e_samples: list[float] = []
    embed_samples: list[float] = []
    classify_samples: list[float] = []
    redundancy_samples: list[float] = []
    contextual_density_samples: list[float] = []
    cross_section_consistency_samples: list[float] = []
    section_pacing_samples: list[float] = []
    source_coverage_samples: list[float] = []
    marks_samples: list[float] = []
    gate_verification: dict[str, Any] = {}
    all_single_embed_calls = True

    try:
        with service:
            host, port = service.address
            for _ in range(warmup):
                embed_call_tracker["count"] = 0
                status, payload = _post_loopback_batch(host, port, items)
                if embed_call_tracker["count"] != 1:
                    all_single_embed_calls = False
                gate_verification = _verify_batch_response(
                    status,
                    payload,
                    expected_ids,
                    repeat_pair,
                    enable_contextual_density=enable_contextual_density,
                    enable_cross_section_consistency=enable_cross_section_consistency,
                    enable_section_pacing=enable_section_pacing,
                    pacing_envelope=envelope,
                    enable_source_coverage=enable_source_coverage,
                    enable_nli=enable_nli,
                    enable_marks=enable_marks,
                    single_embed_call_per_request=all_single_embed_calls,
                )

            for _ in range(repeats):
                embed_call_tracker["count"] = 0
                t0 = time.perf_counter()
                status, payload = _post_loopback_batch(host, port, items)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if embed_call_tracker["count"] != 1:
                    all_single_embed_calls = False
                gate_verification = _verify_batch_response(
                    status,
                    payload,
                    expected_ids,
                    repeat_pair,
                    enable_contextual_density=enable_contextual_density,
                    enable_cross_section_consistency=enable_cross_section_consistency,
                    enable_section_pacing=enable_section_pacing,
                    pacing_envelope=envelope,
                    enable_source_coverage=enable_source_coverage,
                    enable_nli=enable_nli,
                    enable_marks=enable_marks,
                    single_embed_call_per_request=all_single_embed_calls,
                )
                e2e_samples.append(elapsed_ms)
                embed_samples.append(stage_state["embed_ms"])
                classify_samples.append(stage_state["classify_ms"])
                redundancy_samples.append(stage_state["redundancy_ms"])
                if enable_contextual_density:
                    contextual_density_samples.append(stage_state["contextual_density_ms"])
                if enable_cross_section_consistency:
                    cross_section_consistency_samples.append(
                        stage_state["cross_section_consistency_ms"]
                    )
                if enable_section_pacing:
                    section_pacing_samples.append(stage_state["section_pacing_ms"])
                if enable_source_coverage:
                    source_coverage_samples.append(stage_state["source_coverage_ms"])
                if enable_marks:
                    marks_samples.append(stage_state["marks_ms"])
    finally:
        handler.shutdown()

    e2e_stats = _summarize_ms(e2e_samples)
    peak_vram_fn = getattr(base_embed, "peak_vram_mb", None)
    peak_vram = peak_vram_fn() if callable(peak_vram_fn) else None

    stage_breakdown_ms: dict[str, dict[str, float]] = {
        "embed_ms": _summarize_ms(embed_samples),
        "classify_ms": _summarize_ms(classify_samples),
        "redundancy_ms": _summarize_ms(redundancy_samples),
    }
    if enable_contextual_density:
        stage_breakdown_ms["contextual_density_ms"] = _summarize_ms(contextual_density_samples)
    if enable_cross_section_consistency:
        stage_breakdown_ms["cross_section_consistency_ms"] = _summarize_ms(
            cross_section_consistency_samples
        )
    if enable_section_pacing:
        stage_breakdown_ms["section_pacing_ms"] = _summarize_ms(section_pacing_samples)
    if enable_source_coverage:
        stage_breakdown_ms["source_coverage_ms"] = _summarize_ms(source_coverage_samples)
    if enable_marks:
        stage_breakdown_ms["marks_ms"] = _summarize_ms(marks_samples)

    summary: dict[str, Any] = {
        "schema": "ly01-live-onnx-service-bench/1",
        "basis": "LLM-built / synthetic benchmark (provisional)",
        "offline": True,
        "embedder": embedder,
        "embed_model_id": getattr(base_embed, "model_id", embedder),
        "device": device,
        "gpu_name": getattr(base_embed, "device_name", device),
        "precision": getattr(base_embed, "precision", "fp32"),
        "embed_load_s": getattr(base_embed, "load_s", 0.0),
        "peak_vram_mb": peak_vram,
        "onnx_model": str(Path(onnx_path)),
        "onnx_kind": getattr(base_classify, "onnx_kind", None),
        "onnx_dim": getattr(base_classify, "onnx_dim", None),
        "onnx_num_labels": len(getattr(base_classify, "onnx_labels", ())),
        "onnx_calibrator": getattr(base_classify, "calibrator_method", None),
        "redundancy_threshold": redundancy_threshold,
        "enabled_kinds": sorted(k for k, f in handler.flags.items() if f.enabled),
        "enable_contextual_density": enable_contextual_density,
        "enable_cross_section_consistency": enable_cross_section_consistency,
        "enable_section_pacing": enable_section_pacing,
        "pacing_envelope_path": str(Path(pacing_envelope_path)) if enable_section_pacing else None,
        "enable_source_coverage": enable_source_coverage,
        "source_facts_path": (
            str(Path(source_facts_path))
            if (enable_source_coverage and source_facts_path is not None)
            else None
        ),
        "enable_nli": enable_nli,
        "nli_model_id": nli_model if enable_nli else None,
        "nli_load_s": round(nli_load_s, 4),
        "enable_marks": enable_marks,
        "marks_summary_path": (
            str(Path(marks_summary_path))
            if (enable_marks and marks_summary_path is not None)
            else None
        ),
        "marks_head_count": marks_head_count,
        "warmup": warmup,
        "repeats": repeats,
        "scale_sentences": scale_sentences,
        "n_sentences": len(items),
        "synthetic_sections": synthetic_sections,
        "synthetic_sentences": len(items),
        "synthetic_repeat_pairs": synthetic_repeat_pairs,
        "http_status": gate_verification["http_status"],
        "gate_verification": gate_verification,
        "latency_ms": {
            **e2e_stats,
            "target_ms": TARGET_WARM_LATENCY_MS,
            "under_100ms_median": e2e_stats["median_ms"] < TARGET_WARM_LATENCY_MS,
            "under_100ms_p95": e2e_stats["p95_ms"] < TARGET_WARM_LATENCY_MS,
        },
        "stage_breakdown_ms": stage_breakdown_ms,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
    }

    # Final I8 + D-197 self-check on counts-only JSON payload before persisting.
    blob = json.dumps(summary, sort_keys=True, ensure_ascii=False, allow_nan=False)
    lint_non_directive_label(blob)
    low_blob = blob.lower()
    for banned in BANNED_WORDS:
        if banned in low_blob:
            raise RuntimeError(f"I8 violation: banned word {banned!r} in benchmark summary")

    _write_json_atomic(safe_out, summary)
    return summary


def _cmd_serve(args: argparse.Namespace) -> int:
    service, handler = build_live_analysis_service(
        onnx_path=args.onnx_model,
        embedder=args.embedder,
        device=args.device,
        host=args.host,
        port=args.port,
        redundancy_threshold=args.redundancy_threshold,
        enforce_gates=True,
        enable_contextual_density=args.enable_contextual_density,
        enable_cross_section_consistency=args.enable_cross_section_consistency,
        enable_section_pacing=args.enable_section_pacing,
        pacing_envelope_path=args.pacing_envelope_json,
        enable_source_coverage=args.enable_source_coverage,
        source_facts_path=args.source_facts_json,
        enable_nli=args.enable_nli,
        nli_model=args.nli_model,
        enable_marks=args.enable_marks,
        marks_summary_path=args.marks_summary_json,
    )
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)
    try:
        with service:
            host, port = service.address
            ready = {
                "url": f"http://{host}:{port}",
                "onnx_model": str(args.onnx_model),
                "embedder": args.embedder,
                "enabled_kinds": sorted(k for k, f in handler.flags.items() if f.enabled),
            }
            sys.stdout.write(json.dumps(ready, sort_keys=True) + "\n")
            sys.stdout.flush()
            while not stop_event.is_set():
                stop_event.wait(timeout=0.5)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        handler.shutdown()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    summary = run_benchmark(
        onnx_path=args.onnx_model,
        out_path=args.out,
        embedder=args.embedder,
        device=args.device,
        warmup=args.warmup,
        repeats=args.repeats,
        redundancy_threshold=args.redundancy_threshold,
        enable_contextual_density=args.enable_contextual_density,
        enable_cross_section_consistency=args.enable_cross_section_consistency,
        enable_section_pacing=args.enable_section_pacing,
        pacing_envelope_path=args.pacing_envelope_json,
        enable_source_coverage=args.enable_source_coverage,
        source_facts_path=args.source_facts_json,
        enable_nli=args.enable_nli,
        nli_model=args.nli_model,
        enable_marks=args.enable_marks,
        marks_summary_path=args.marks_summary_json,
        scale_sentences=args.scale_sentences,
    )
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m service.live_analysis_server")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start loopback live analysis HTTP server")
    serve_p.add_argument("--onnx-model", required=True, help="Path to exported PT-05 .onnx model")
    serve_p.add_argument("--embedder", choices=("bge-m3", "hash-stub"), default="bge-m3")
    serve_p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=0)
    serve_p.add_argument("--redundancy-threshold", type=float, default=0.85)
    serve_p.add_argument(
        "--enable-contextual-density",
        action="store_true",
        default=False,
        help="Opt-in D-192 P1 contextual density/restatement signals (default: off per I6)",
    )
    serve_p.add_argument(
        "--enable-cross-section-consistency",
        action="store_true",
        default=False,
        help="Opt-in D-192 P2 cross-section numerical/date consistency signals (default: off per I6)",
    )
    serve_p.add_argument(
        "--enable-section-pacing",
        action="store_true",
        default=False,
        help="Opt-in D-192 P1 empirical section pacing signals (default: off per I6)",
    )
    serve_p.add_argument(
        "--pacing-envelope-json",
        default=None,
        help="Path to empirical PacingEnvelope JSON file (used with --enable-section-pacing)",
    )
    serve_p.add_argument(
        "--enable-source-coverage",
        action="store_true",
        default=False,
        help="Opt-in D-192 P3 source-coverage omission signals (default: off per I6)",
    )
    serve_p.add_argument(
        "--source-facts-json",
        default=None,
        help="Path to source facts JSON file (used with --enable-source-coverage)",
    )
    serve_p.add_argument(
        "--enable-nli",
        action="store_true",
        default=False,
        help="Opt-in shared local DeBERTa-NLI scorer for D-192 P1/P2/P3 detectors (default: off per I6)",
    )
    serve_p.add_argument(
        "--nli-model",
        default=DEFAULT_NLI_MODEL_ID,
        help="Local NLI model identifier (used with --enable-nli)",
    )
    serve_p.add_argument(
        "--enable-marks",
        action="store_true",
        default=False,
        help="Opt-in distilled G-04 8-mark CPU ONNX signals (default: off per I6)",
    )
    serve_p.add_argument(
        "--marks-summary-json",
        default=None,
        help="Path to distill_marks_summary.json (used with --enable-marks)",
    )

    bench_p = sub.add_parser("bench", help="Run loopback HTTP /v1/batch smoke and latency benchmark")
    bench_p.add_argument("--onnx-model", required=True, help="Path to exported PT-05 .onnx model")
    bench_p.add_argument("--out", required=True, help="Destination counts-only JSON path")
    bench_p.add_argument("--embedder", choices=("bge-m3", "hash-stub"), default="bge-m3")
    bench_p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    bench_p.add_argument("--warmup", type=int, default=5)
    bench_p.add_argument("--repeats", type=int, default=20)
    bench_p.add_argument("--redundancy-threshold", type=float, default=0.85)
    bench_p.add_argument(
        "--enable-contextual-density",
        action="store_true",
        default=False,
        help="Opt-in D-192 P1 contextual density/restatement signals (default: off per I6)",
    )
    bench_p.add_argument(
        "--enable-cross-section-consistency",
        action="store_true",
        default=False,
        help="Opt-in D-192 P2 cross-section numerical/date consistency signals (default: off per I6)",
    )
    bench_p.add_argument(
        "--enable-section-pacing",
        action="store_true",
        default=False,
        help="Opt-in D-192 P1 empirical section pacing signals (default: off per I6)",
    )
    bench_p.add_argument(
        "--pacing-envelope-json",
        default=None,
        help="Path to empirical PacingEnvelope JSON file (used with --enable-section-pacing)",
    )
    bench_p.add_argument(
        "--enable-source-coverage",
        action="store_true",
        default=False,
        help="Opt-in D-192 P3 source-coverage omission signals (default: off per I6)",
    )
    bench_p.add_argument(
        "--source-facts-json",
        default=None,
        help="Path to source facts JSON file (used with --enable-source-coverage)",
    )
    bench_p.add_argument(
        "--enable-nli",
        action="store_true",
        default=False,
        help="Opt-in shared local DeBERTa-NLI scorer for D-192 P1/P2/P3 detectors (default: off per I6)",
    )
    bench_p.add_argument(
        "--nli-model",
        default=DEFAULT_NLI_MODEL_ID,
        help="Local NLI model identifier (used with --enable-nli)",
    )
    bench_p.add_argument(
        "--enable-marks",
        action="store_true",
        default=False,
        help="Opt-in distilled G-04 8-mark CPU ONNX signals (default: off per I6)",
    )
    bench_p.add_argument(
        "--marks-summary-json",
        default=None,
        help="Path to distill_marks_summary.json (used with --enable-marks)",
    )
    bench_p.add_argument(
        "--scale-sentences",
        type=int,
        default=None,
        help="Optional synthetic scaling workload sentence count (>= 12; default: None preserves built-in fixture)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "bench":
        return _cmd_bench(args)
    raise ValueError(f"unknown command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
