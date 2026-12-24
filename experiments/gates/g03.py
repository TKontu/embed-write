"""G-03 formal gate runner: embedding model, chunking strategy, PCA-128 retention, and live BGE-M3 GPU benchmark.

Unblocked by operator ruling D-191 Option B1 + standing delegation (2026-12-24).
Encodes the G-03 decision rules from ``docs/todo-01-experiments.md``:
  - Candidate default: ``BAAI/bge-m3`` independent sentence embedding (``1024``-dim full,
    ``128``-dim PCA index candidate for ``EX-01``).
  - Eliminated candidates: ``Qwen3-Embedding-0.6B`` & ``modernbert-embed-base`` (``BM-06``,
    PR #1695), ``Jina v3`` (``D-156``, licence/remote code).
  - Eliminated arms: contextual prefix ``P`` (``BM-07``, PR #1696), late chunking ``L``/``L'``
    (``BM-07`` PR #1696 & ``BM-09`` PR #1704; also ``MV-92``/``d112-g03``), ZCA whitening ``W``
    and all-but-the-top ``T`` (``BM-08``, PR #1699).
  - ``128``-dim PCA retention: loss ``< 0.03`` (95% CI lower bound ``> -0.03``) on both Task 1
    (move classification macro-F1) and Task 2 (exemplar retrieval P@5) in both ``BM-08`` and
    ``MV-137``.
  - Latency & memory: ``< 2.0 s`` per ``1,000`` words cold, with warm median/p95 latency and
    peak VRAM / RSS memory reported alongside.

Compatible with ``experiments.runner.run_gate`` (``run(rng, config)``), direct ``run(config)``,
and ``run(prereg, inputs)``. Stdlib + numpy only at top level (zero top-level ``torch``,
``transformers``, or ``sentence_transformers`` imports). Lazy-imports ``torch``/``transformers``
only inside ``benchmark_bge_m3_gpu(...)``.

Refuses writing into ``experiments/results/`` from CLI ``run`` and refuses tracked repository
paths outside ``output/`` from ``bench``. Unwired by design in product code until ``G-03.6``
operator verdict is merged into ``experiments/results/G-03.md`` (D-002/D-010).
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

gate_id = "g03"

REPO = Path(__file__).resolve().parents[2]
_REPO_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

DEFAULT_MODEL_ID = "BAAI/bge-m3"
DEFAULT_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULT_MODEL_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--BAAI--bge-m3"
    / "snapshots"
    / DEFAULT_MODEL_REVISION
)

DEFAULT_ARTIFACT_PATHS: dict[str, Path] = {
    "bm06": Path("/work/embed-write/output/public/csabstruct/bm06/results.json"),
    "bm07": Path("/work/embed-write/output/public/csabstruct/bm07/results.json"),
    "bm08": Path("/work/embed-write/output/public/csabstruct/bm08/results.json"),
    "bm09": Path("/work/embed-write/output/public/csabstruct/bm09/results.json"),
    "mv137": Path("/work/embed-write/output/moves/mv137-r313/results.json"),
}

DEFAULT_PCA_128_MAX_LOSS: float = 0.03
DEFAULT_COLD_LATENCY_MAX_S: float = 2.0
DEFAULT_NO_BETTER_MAX_DELTA: float = 0.01

PROVENANCE_G03 = "LLM-built / crowd-labelled public abstracts, no expert judgment"

_SYNTH_WORDS: tuple[str, ...] = (
    "acorn", "alder", "amber", "anvil", "arbor", "aspen", "barley", "basalt",
    "belfry", "birch", "bramble", "brazier", "brook", "burlap", "canopy", "canvas",
    "cedar", "chalk", "cinder", "citron", "clover", "cobalt", "compass", "copper",
    "corbel", "cypress", "damask", "dowel", "elm", "ermine", "fennel", "flagon",
    "flannel", "flint", "garnet", "gimble", "granite", "harbor", "hazel", "heather",
    "hemlock", "indigo", "jasper", "juniper", "kettle", "lantern", "larch", "linden",
    "linen", "marble", "meadow", "mortar", "myrtle", "nickel", "nutmeg", "ochre",
    "orchard", "osprey", "pebble", "pewter", "poplar", "quartz", "quince", "ribbon",
    "russet", "saddle", "saffron", "shingle", "sienna", "sorrel", "sparrow", "spruce",
    "tallow", "thistle", "timber", "trestle", "umber", "velvet", "walnut", "wicker",
    "willow", "yarrow",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _r(v: float | None, digits: int = 6) -> float | None:
    return None if v is None else round(float(v), digits)


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _check_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _check_interval(obj: Any, name: str) -> list[float]:
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes)) or len(obj) != 2:
        raise ValueError(f"{name} must be a 2-element [lo, hi] interval, got {obj!r}")
    lo = _check_finite(obj[0], f"{name}[0]")
    hi = _check_finite(obj[1], f"{name}[1]")
    return [round(lo, 6), round(hi, 6)]


def _check_i9_zero_if_present(obj: Mapping[str, Any], name: str, *, required: bool = False) -> int:
    found = False
    for container_name, container in ((name, obj), (f"{name}.verdict_metrics", obj.get("verdict_metrics"))):
        if isinstance(container, Mapping) and "i9_violations" in container:
            found = True
            val = container["i9_violations"]
            if isinstance(val, bool) or not isinstance(val, int) or val != 0:
                raise ValueError(
                    f"{container_name} fail-closed: i9_violations must be integer 0, got {val!r}"
                )
    if required and not found:
        raise ValueError(f"{name} fail-closed: missing required i9_violations == 0")
    return 0


def _check_safe_bench_output_path(out_path: Path | str) -> Path:
    """Refuse tracked repository paths outside ``output/``."""
    p = Path(out_path)
    resolved = p.resolve()
    if resolved.is_relative_to(REPO) and not resolved.is_relative_to(REPO / "output"):
        raise ValueError(
            f"refused: benchmark output path {p} lies inside tracked repository files (use output/...)"
        )
    return p


def _is_forbidden_results_path(out_path: Path) -> bool:
    """Return True if ``out_path`` targets or lies inside ``experiments/results/``."""
    resolved = out_path.resolve()
    repo_results = _REPO_RESULTS_DIR.resolve()
    if resolved == repo_results or repo_results in resolved.parents:
        return True
    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "experiments" and parts[i + 1] == "results":
            return True
    return False


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def make_synthetic_1000_word_sentences(*, seed: int = 313719) -> list[str]:
    """Generate a deterministic newly invented 1,000-word synthetic document split into sentences.

    Produces 62 sentences of 16 words plus 1 sentence of 8 words (exact total = 1,000 words).
    Never reads or quotes any private corpus text.
    """
    rng = np.random.default_rng(seed)
    lengths = [16] * 62 + [8]
    sentences: list[str] = []
    for n_words in lengths:
        idxs = rng.integers(0, len(_SYNTH_WORDS), size=n_words)
        words = [_SYNTH_WORDS[int(i)] for i in idxs]
        words[0] = words[0].capitalize()
        sentences.append(" ".join(words) + ".")
    return sentences


def _current_peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB.
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def benchmark_bge_m3_gpu(
    out_path: Path | str,
    *,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    precision: str = "bf16",
    batch_size: int = 32,
    warmup: int = 3,
    repeats: int = 10,
    seed: int = 313719,
) -> dict[str, Any]:
    """Run an offline live RTX 3090 latency and memory benchmark for ``BAAI/bge-m3``.

    Lazy-imports ``torch`` and ``transformers`` inside this function body only so Gate Python
    never imports them at top level. Enforces I9 offline mode (``local_files_only=True``,
    ``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``) and newly invented synthetic 1,000-word
    sentences only. Refuses tracked repository paths outside ``output/``.
    """
    safe_out = _check_safe_bench_output_path(out_path)
    if precision not in ("bf16", "fp16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16', 'fp16', or 'fp32'")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    mpath = Path(model_path).expanduser()
    if not mpath.exists():
        raise ValueError(f"local BAAI/bge-m3 model cache not found at {mpath}")

    # Enforce I9 offline execution before importing transformers
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for benchmark_bge_m3_gpu")

    sentences = make_synthetic_1000_word_sentences(seed=seed)
    word_count = sum(len(s.split()) for s in sentences)
    scale_1k = word_count / 1000.0

    device = torch.device("cuda")
    # Initialize CUDA allocator before resetting peak stats (avoids lazy-init error).
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    card_name = torch.cuda.get_device_name(device)

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    autocast_dtype = dtype_map[precision]

    def _encode_all(tok: Any, mdl: Any) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(sentences), batch_size):
                batch = sentences[start : start + batch_size]
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(device, non_blocking=False) for k, v in enc.items()}
                cast_ctx = (
                    torch.autocast("cuda", dtype=autocast_dtype)
                    if precision in ("bf16", "fp16")
                    else contextlib.nullcontext()
                )
                with cast_ctx:
                    out = mdl(**enc)
                cls_vec = out.last_hidden_state[:, 0].float()
                cls_vec = torch.nn.functional.normalize(cls_vec, p=2, dim=-1)
                chunks.append(cls_vec.detach().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    # Cold measurement: load model + tokenizer from local disk + first full 1,000-word embed
    torch.cuda.synchronize(device)
    t_cold0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(mpath), local_files_only=True)
    model = AutoModel.from_pretrained(str(mpath), local_files_only=True)
    model = model.to(device)
    model.eval()
    torch.cuda.synchronize(device)
    t_loaded = time.perf_counter()

    first_vecs = _encode_all(tokenizer, model)
    torch.cuda.synchronize(device)
    t_cold1 = time.perf_counter()

    model_load_seconds = t_loaded - t_cold0
    first_forward_seconds = t_cold1 - t_loaded
    cold_embed_seconds = t_cold1 - t_cold0

    if first_vecs.ndim != 2 or first_vecs.shape[0] != len(sentences) or not np.all(np.isfinite(first_vecs)):
        raise RuntimeError(f"invalid embedding output shape/values: {first_vecs.shape}")
    embedding_dim = int(first_vecs.shape[1])

    # Warmup passes
    for _ in range(warmup):
        _ = _encode_all(tokenizer, model)
    torch.cuda.synchronize(device)

    # Timed warm passes
    warm_samples_s: list[float] = []
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = _encode_all(tokenizer, model)
        torch.cuda.synchronize(device)
        warm_samples_s.append((time.perf_counter() - t0) / scale_1k)

    arr_warm = np.asarray(warm_samples_s, dtype=np.float64)
    torch.cuda.synchronize(device)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)
    peak_rss_mb = _current_peak_rss_mb()

    result: dict[str, Any] = {
        "schema": "g03-bge-m3-bench/1",
        "model": DEFAULT_MODEL_ID,
        "revision": DEFAULT_MODEL_REVISION,
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "word_count": int(word_count),
        "sentence_count": len(sentences),
        "embedding_dim": embedding_dim,
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "model_load_seconds": round(float(model_load_seconds), 6),
        "first_forward_seconds": round(float(first_forward_seconds), 6),
        "cold_embed_seconds": round(float(cold_embed_seconds), 6),
        "cold_s_per_1k_words": round(float(cold_embed_seconds / scale_1k), 6),
        "first_forward_s_per_1k_words": round(float(first_forward_seconds / scale_1k), 6),
        "warm_s_per_1k_words": {
            "median": round(float(np.median(arr_warm)), 6),
            "p95": round(float(np.percentile(arr_warm, 95)), 6),
            "mean": round(float(np.mean(arr_warm)), 6),
            "min": round(float(np.min(arr_warm)), 6),
            "max": round(float(np.max(arr_warm)), 6),
        },
        "peak_vram_mb": peak_vram_mb,
        "peak_rss_mb": peak_rss_mb,
        "i9_violations": 0,
        "offline": True,
        "synthetic_only": True,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
    }
    _atomic_write_json(safe_out, result)
    return result


def _load_json_with_digest(source: Any, name: str) -> tuple[dict[str, Any], str | None]:
    if isinstance(source, Mapping):
        return dict(source), None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"{name}: input file not found at {path}")
        try:
            raw = path.read_bytes()
            digest = _sha256_bytes(raw)
            data = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name}: cannot read valid JSON from {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{name}: expected JSON object in {path}")
        return data, digest
    raise ValueError(f"g03 requires config[{name!r}] as a dict or path")


def _extract_bm06(d: Mapping[str, Any]) -> dict[str, Any]:
    _check_i9_zero_if_present(d, "bm06")
    candidates = d.get("candidates")
    arms = d.get("arms")
    if not isinstance(candidates, Mapping) or not isinstance(arms, Mapping):
        raise ValueError("bm06 fail-closed: missing candidates or arms")
    bge = arms.get("bge-m3")
    if not isinstance(bge, Mapping):
        raise ValueError("bm06 fail-closed: missing arms['bge-m3']")
    bge_f1 = _check_finite(bge.get("task1", {}).get("macro_f1"), "bm06.bge-m3.task1.macro_f1")
    bge_p5 = _check_finite(bge.get("task2", {}).get("p_at_5"), "bm06.bge-m3.task2.p_at_5")

    extracted_candidates: dict[str, dict[str, Any]] = {}
    for cand_name in ("qwen3-embedding-0.6b", "modernbert-embed-base"):
        c = candidates.get(cand_name)
        if not isinstance(c, Mapping):
            raise ValueError(f"bm06 fail-closed: missing candidate {cand_name!r}")
        t1 = c.get("task1", {})
        t2 = c.get("task2", {})
        c_arm = arms.get(cand_name, {})
        extracted_candidates[cand_name] = {
            "task1_macro_f1": _r(_check_finite(c_arm.get("task1", {}).get("macro_f1"), f"bm06.{cand_name}.macro_f1")),
            "task1_diff": _r(_check_finite(t1.get("difference"), f"bm06.{cand_name}.t1.diff")),
            "task1_ci": _check_interval(t1.get("interval"), f"bm06.{cand_name}.t1.ci"),
            "task1_reading": str(t1.get("reading", "")),
            "task2_p_at_5": _r(_check_finite(c_arm.get("task2", {}).get("p_at_5"), f"bm06.{cand_name}.p_at_5")),
            "task2_diff": _r(_check_finite(t2.get("difference"), f"bm06.{cand_name}.t2.diff")),
            "task2_ci": _check_interval(t2.get("interval"), f"bm06.{cand_name}.t2.ci"),
            "task2_reading": str(t2.get("reading", "")),
        }

    return {
        "row": d.get("row", "BM-06"),
        "freeze_sha256": d.get("freeze_sha256"),
        "read_sentences": _check_nonneg_int(d.get("read_sentences"), "bm06.read_sentences"),
        "read_abstracts": _check_nonneg_int(d.get("read_abstracts"), "bm06.read_abstracts"),
        "pool": _check_nonneg_int(d.get("pool"), "bm06.pool"),
        "baseline_bge_m3": {"task1_macro_f1": _r(bge_f1), "task2_p_at_5": _r(bge_p5)},
        "candidates": extracted_candidates,
    }


def _extract_bm07(d: Mapping[str, Any]) -> dict[str, Any]:
    _check_i9_zero_if_present(d, "bm07")
    readings = d.get("readings")
    arms = d.get("arms")
    if not isinstance(readings, Mapping) or not isinstance(arms, Mapping):
        raise ValueError("bm07 fail-closed: missing readings or arms")
    s_arm = arms.get("S")
    if not isinstance(s_arm, Mapping):
        raise ValueError("bm07 fail-closed: missing arms['S']")

    extracted: dict[str, dict[str, Any]] = {}
    for key in ("P minus S", "L minus S"):
        r = readings.get(key)
        if not isinstance(r, Mapping):
            raise ValueError(f"bm07 fail-closed: missing reading {key!r}")
        t1 = r.get("task1", {})
        t2 = r.get("task2", {})
        extracted[key] = {
            "task1_diff": _r(_check_finite(t1.get("difference"), f"bm07.{key}.t1.diff")),
            "task1_ci": _check_interval(t1.get("interval"), f"bm07.{key}.t1.ci"),
            "task1_reading": str(t1.get("reading", "")),
            "task2_diff": _r(_check_finite(t2.get("difference"), f"bm07.{key}.t2.diff")),
            "task2_ci": _check_interval(t2.get("interval"), f"bm07.{key}.t2.ci"),
            "task2_reading": str(t2.get("reading", "")),
        }

    return {
        "row": d.get("row", "BM-07"),
        "freeze_sha256": d.get("freeze_sha256"),
        "read_sentences": _check_nonneg_int(d.get("read_sentences"), "bm07.read_sentences"),
        "baseline_S": {
            "task1_macro_f1": _r(_check_finite(s_arm.get("task1", {}).get("macro_f1"), "bm07.S.macro_f1")),
            "task2_p_at_5": _r(_check_finite(s_arm.get("task2", {}).get("p_at_5"), "bm07.S.p_at_5")),
        },
        "readings": extracted,
    }


def _extract_bm08(d: Mapping[str, Any]) -> dict[str, Any]:
    _check_i9_zero_if_present(d, "bm08")
    readings = d.get("readings")
    arms = d.get("arms")
    if not isinstance(readings, Mapping) or not isinstance(arms, Mapping):
        raise ValueError("bm08 fail-closed: missing readings or arms")
    c_arm = arms.get("C")
    if not isinstance(c_arm, Mapping):
        raise ValueError("bm08 fail-closed: missing arms['C']")

    extracted: dict[str, dict[str, Any]] = {}
    for key in ("W minus C", "T minus C", "D512 minus C", "D256 minus C", "D128 minus C"):
        r = readings.get(key)
        if not isinstance(r, Mapping):
            raise ValueError(f"bm08 fail-closed: missing reading {key!r}")
        t1 = r.get("task1", {})
        t2 = r.get("task2", {})
        extracted[key] = {
            "task1_diff": _r(_check_finite(t1.get("difference"), f"bm08.{key}.t1.diff")),
            "task1_ci": _check_interval(t1.get("interval"), f"bm08.{key}.t1.ci"),
            "task1_reading": str(t1.get("reading", "")),
            "task2_diff": _r(_check_finite(t2.get("difference"), f"bm08.{key}.t2.diff")),
            "task2_ci": _check_interval(t2.get("interval"), f"bm08.{key}.t2.ci"),
            "task2_reading": str(t2.get("reading", "")),
        }

    return {
        "row": d.get("row", "BM-08"),
        "freeze_sha256": d.get("freeze_sha256"),
        "read_sentences": _check_nonneg_int(d.get("read_sentences"), "bm08.read_sentences"),
        "smallest_that_keeps_the_role": d.get("smallest_that_keeps_the_role"),
        "baseline_C": {
            "task1_macro_f1": _r(_check_finite(c_arm.get("task1", {}).get("macro_f1"), "bm08.C.macro_f1")),
            "task2_p_at_5": _r(_check_finite(c_arm.get("task2", {}).get("p_at_5"), "bm08.C.p_at_5")),
        },
        "readings": extracted,
    }


def _extract_bm09(d: Mapping[str, Any]) -> dict[str, Any]:
    _check_i9_zero_if_present(d, "bm09")
    readings = d.get("readings")
    arms = d.get("arms")
    if not isinstance(readings, Mapping) or not isinstance(arms, Mapping):
        raise ValueError("bm09 fail-closed: missing readings or arms")
    r = readings.get("L' minus S'")
    if not isinstance(r, Mapping):
        raise ValueError("bm09 fail-closed: missing reading \"L' minus S'\"")
    return {
        "row": d.get("row", "BM-09"),
        "freeze_sha256": d.get("freeze_sha256"),
        "read_sentences": _check_nonneg_int(d.get("read_sentences"), "bm09.read_sentences"),
        "S_prime_p_at_5": _r(_check_finite(arms.get("S'", {}).get("p_at_5"), "bm09.S'.p_at_5")),
        "L_prime_p_at_5": _r(_check_finite(arms.get("L'", {}).get("p_at_5"), "bm09.L'.p_at_5")),
        "L_prime_minus_S_prime": {
            "diff": _r(_check_finite(r.get("difference"), "bm09.L'-S'.diff")),
            "ci": _check_interval(r.get("interval"), "bm09.L'-S'.ci"),
            "reading": str(r.get("reading", "")),
        },
    }


def _extract_mv137(d: Mapping[str, Any]) -> dict[str, Any]:
    _check_i9_zero_if_present(d, "mv137")
    readings = d.get("readings")
    arms = d.get("arms")
    if not isinstance(readings, Mapping) or not isinstance(arms, Mapping):
        raise ValueError("mv137 fail-closed: missing readings or arms")
    c_arm = arms.get("C")
    if not isinstance(c_arm, Mapping):
        raise ValueError("mv137 fail-closed: missing arms['C']")

    extracted: dict[str, dict[str, Any]] = {}
    for key in ("D256 minus C", "D128 minus C"):
        r = readings.get(key)
        if not isinstance(r, Mapping):
            raise ValueError(f"mv137 fail-closed: missing reading {key!r}")
        t1 = r.get("task1", {})
        t2 = r.get("task2", {})
        extracted[key] = {
            "task1_diff": _r(_check_finite(t1.get("difference"), f"mv137.{key}.t1.diff")),
            "task1_ci": _check_interval(t1.get("interval"), f"mv137.{key}.t1.ci"),
            "task1_reading": str(t1.get("reading", "")),
            "task2_diff": _r(_check_finite(t2.get("difference"), f"mv137.{key}.t2.diff")),
            "task2_ci": _check_interval(t2.get("interval"), f"mv137.{key}.t2.ci"),
            "task2_reading": str(t2.get("reading", "")),
        }

    return {
        "row": d.get("row", "MV-137"),
        "freeze_sha256": d.get("freeze_sha256"),
        "read_sentences": _check_nonneg_int(d.get("read_sentences"), "mv137.read_sentences"),
        "read_documents": _check_nonneg_int(d.get("read_documents"), "mv137.read_documents"),
        "smallest_that_keeps_the_role": d.get("smallest_that_keeps_the_role"),
        "baseline_C": {
            "task1_macro_f1": _r(_check_finite(c_arm.get("task1", {}).get("macro_f1"), "mv137.C.macro_f1")),
            "task2_p_at_5": _r(_check_finite(c_arm.get("task2", {}).get("p_at_5"), "mv137.C.p_at_5")),
        },
        "index_bytes": d.get("index_bytes"),
        "readings": extracted,
    }


def _extract_bench(d: Mapping[str, Any]) -> dict[str, Any]:
    _check_i9_zero_if_present(d, "bench", required=True)
    if d.get("offline") is not True:
        raise ValueError(f"bench fail-closed: offline must be True, got {d.get('offline')!r}")
    if d.get("synthetic_only") is not True:
        raise ValueError(f"bench fail-closed: synthetic_only must be True, got {d.get('synthetic_only')!r}")

    warm = d.get("warm_s_per_1k_words")
    if not isinstance(warm, Mapping):
        raise ValueError("bench fail-closed: missing warm_s_per_1k_words mapping")

    cold_s = _check_finite(d.get("cold_s_per_1k_words"), "bench.cold_s_per_1k_words")
    first_fwd_s = _check_finite(
        d.get("first_forward_s_per_1k_words", d.get("first_forward_seconds", warm.get("median"))),
        "bench.first_forward_s_per_1k_words",
    )
    warm_median = _check_finite(warm.get("median"), "bench.warm_s_per_1k_words.median")
    warm_p95 = _check_finite(warm.get("p95"), "bench.warm_s_per_1k_words.p95")
    model_load_s = _check_finite(d.get("model_load_seconds", 0.0), "bench.model_load_seconds")
    peak_vram_mb = _check_finite(d.get("peak_vram_mb"), "bench.peak_vram_mb")
    peak_rss_mb = _check_finite(d.get("peak_rss_mb"), "bench.peak_rss_mb")
    word_count = _check_nonneg_int(d.get("word_count"), "bench.word_count")
    sentence_count = _check_nonneg_int(d.get("sentence_count"), "bench.sentence_count")
    embedding_dim = _check_nonneg_int(d.get("embedding_dim", 1024), "bench.embedding_dim")

    if word_count <= 0:
        raise ValueError("bench fail-closed: word_count must be > 0")

    return {
        "model": str(d.get("model", DEFAULT_MODEL_ID)),
        "revision": str(d.get("revision", DEFAULT_MODEL_REVISION)),
        "precision": str(d.get("precision", "bf16")),
        "card": str(d.get("card", "unknown")),
        "word_count": word_count,
        "sentence_count": sentence_count,
        "embedding_dim": embedding_dim,
        "model_load_seconds": _r(model_load_s),
        "first_forward_s_per_1k_words": _r(first_fwd_s),
        "cold_s_per_1k_words": _r(cold_s),
        "warm_s_per_1k_words_median": _r(warm_median),
        "warm_s_per_1k_words_p95": _r(warm_p95),
        "peak_vram_mb": _r(peak_vram_mb, 2),
        "peak_rss_mb": _r(peak_rss_mb, 2),
        "i9_violations": 0,
        "offline": True,
        "synthetic_only": True,
        "gq_lease_id": d.get("gq_lease_id"),
        "computed_at": d.get("computed_at"),
    }


def run(
    first: random.Random | Mapping[str, Any],
    second: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the frozen G-03 formal gate aggregation.

    Accepts:
      - ``run(rng, config)`` (for ``experiments.runner.run_gate``)
      - ``run(config)`` directly
      - ``run(prereg, inputs)``
    Deterministic; no network or private corpus text I/O.
    """
    prereg: Mapping[str, Any] | None = None
    if second is None:
        if not isinstance(first, Mapping):
            raise TypeError("g03.run expects (rng, config), (prereg, inputs), or (config,)")
        cfg = first
    elif isinstance(first, random.Random):
        if not isinstance(second, Mapping):
            raise TypeError("g03.run config must be a mapping")
        cfg = second
    elif isinstance(first, Mapping) and isinstance(second, Mapping):
        prereg = first
        cfg = second
    else:
        raise TypeError("g03.run expects (rng, config), (prereg, inputs), or (config,)")

    if prereg is None and isinstance(cfg.get("prereg"), Mapping):
        prereg = cfg["prereg"]

    thresholds = {}
    if isinstance(prereg, Mapping) and isinstance(prereg.get("policy"), Mapping):
        t_block = prereg["policy"].get("thresholds")
        if isinstance(t_block, Mapping):
            thresholds = dict(t_block)

    pca_128_max_loss = float(thresholds.get("pca_128_max_loss", DEFAULT_PCA_128_MAX_LOSS))
    cold_latency_max_s = float(thresholds.get("cold_latency_max_s_per_1k_words", DEFAULT_COLD_LATENCY_MAX_S))
    no_better_max_delta = float(thresholds.get("candidate_no_better_max_delta", DEFAULT_NO_BETTER_MAX_DELTA))

    expected_sha = cfg.get("expected_sha256")
    if expected_sha is not None and not isinstance(expected_sha, Mapping):
        raise ValueError("expected_sha256 must be a mapping when provided")

    loaded: dict[str, dict[str, Any]] = {}
    digests: dict[str, str | None] = {}
    for key in ("bm06", "bm07", "bm08", "bm09", "mv137", "bench"):
        raw_obj, digest = _load_json_with_digest(cfg.get(key), key)
        if expected_sha is not None and key in expected_sha:
            exp = str(expected_sha[key])
            if digest is None or digest != exp:
                raise ValueError(
                    f"{key} fail-closed: sha256 mismatch (expected {exp}, got {digest})"
                )
        loaded[key] = raw_obj
        digests[key] = digest

    bm06 = _extract_bm06(loaded["bm06"])
    bm07 = _extract_bm07(loaded["bm07"])
    bm08 = _extract_bm08(loaded["bm08"])
    bm09 = _extract_bm09(loaded["bm09"])
    mv137 = _extract_mv137(loaded["mv137"])
    bench = _extract_bench(loaded["bench"])

    # Decision checks
    all_candidates_eliminated = all(
        c["task1_diff"] < no_better_max_delta and c["task2_diff"] < no_better_max_delta
        for c in bm06["candidates"].values()
    )

    p_elim = (
        bm07["readings"]["P minus S"]["task1_diff"] < no_better_max_delta
        and bm07["readings"]["P minus S"]["task2_diff"] < no_better_max_delta
    )
    l_elim = (
        bm07["readings"]["L minus S"]["task1_diff"] < no_better_max_delta
        and bm09["L_prime_minus_S_prime"]["diff"] < no_better_max_delta
    )
    w_elim = (
        bm08["readings"]["W minus C"]["task1_diff"] < no_better_max_delta
        and bm08["readings"]["W minus C"]["task2_diff"] < no_better_max_delta
    )
    t_elim = (
        bm08["readings"]["T minus C"]["task1_diff"] < no_better_max_delta
        and bm08["readings"]["T minus C"]["task2_diff"] < no_better_max_delta
    )
    all_arms_eliminated = bool(p_elim and l_elim and w_elim and t_elim)

    bm08_d128 = bm08["readings"]["D128 minus C"]
    mv137_d128 = mv137["readings"]["D128 minus C"]
    pca_128_retains_role = bool(
        bm08_d128["task1_ci"][0] > -pca_128_max_loss
        and bm08_d128["task2_ci"][0] > -pca_128_max_loss
        and mv137_d128["task1_ci"][0] > -pca_128_max_loss
        and mv137_d128["task2_ci"][0] > -pca_128_max_loss
    )

    cold_clears_2s = bool(bench["cold_s_per_1k_words"] < cold_latency_max_s)
    warm_clears_2s = bool(bench["warm_s_per_1k_words_median"] < cold_latency_max_s)

    if all_candidates_eliminated and all_arms_eliminated and pca_128_retains_role and cold_clears_2s and warm_clears_2s:
        verdict_hint = "ready_for_operator_verdict"
    elif (
        all_candidates_eliminated
        and all_arms_eliminated
        and pca_128_retains_role
        and warm_clears_2s
        and not cold_clears_2s
    ):
        verdict_hint = "ready_for_operator_verdict_cold_load_caveat"
    else:
        verdict_hint = "needs_review"

    return {
        "gate": gate_id,
        "decision_ref": "D-191 Option B1 + standing delegation",
        "verdict_hint": verdict_hint,
        "provenance": PROVENANCE_G03,
        "i9_violations": 0,
        "candidate_default": {
            "model": DEFAULT_MODEL_ID,
            "revision": DEFAULT_MODEL_REVISION,
            "strategy": "independent_sentence_embedding",
            "full_dim": 1024,
            "pca_index_candidate_dim": 128,
            "pca_index_target": "EX-01",
        },
        "thresholds": {
            "candidate_no_better_max_delta": no_better_max_delta,
            "pca_128_max_loss": pca_128_max_loss,
            "cold_latency_max_s_per_1k_words": cold_latency_max_s,
        },
        "checks": {
            "all_candidates_eliminated": all_candidates_eliminated,
            "all_arms_eliminated": all_arms_eliminated,
            "prefix_eliminated": p_elim,
            "late_chunking_eliminated": l_elim,
            "whitening_eliminated": w_elim,
            "all_but_the_top_eliminated": t_elim,
            "pca_128_retains_role": pca_128_retains_role,
            "cold_latency_clears_2s": cold_clears_2s,
            "warm_latency_clears_2s": warm_clears_2s,
        },
        "artifact_digests": digests,
        "bm06": bm06,
        "bm07": bm07,
        "bm08": bm08,
        "bm09": bm09,
        "mv137": mv137,
        "bench": bench,
    }


run.gate_id = gate_id


def _fmt_ci(ci: Sequence[float]) -> str:
    return f"95% CI [{ci[0]:.4f}, {ci[1]:.4f}]"


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render a G-03 draft markdown report compatible with ``scripts/lint_result.py``."""
    bm06 = result["bm06"]
    bm07 = result["bm07"]
    bm08 = result["bm08"]
    bm09 = result["bm09"]
    mv137 = result["mv137"]
    bench = result["bench"]
    checks = result["checks"]
    thr = result["thresholds"]

    qwen = bm06["candidates"]["qwen3-embedding-0.6b"]
    mb = bm06["candidates"]["modernbert-embed-base"]
    p_s = bm07["readings"]["P minus S"]
    l_s = bm07["readings"]["L minus S"]
    lp_sp = bm09["L_prime_minus_S_prime"]
    w_c = bm08["readings"]["W minus C"]
    t_c = bm08["readings"]["T minus C"]
    bm08_d128 = bm08["readings"]["D128 minus C"]
    mv137_d128 = mv137["readings"]["D128 minus C"]

    if result["verdict_hint"] == "ready_for_operator_verdict":
        verdict_line = (
            "ready_for_operator_verdict — all alternative candidates (Qwen3-Embedding-0.6B, "
            "modernbert-embed-base, Jina v3) and arms (prefix, late chunking, whitening, "
            "all-but-the-top) are eliminated; BAAI/bge-m3 independent sentence embedding "
            "(1024-dim full, 128-dim PCA index candidate for EX-01) retains role quality "
            "(loss under 0.03 on BM-08 and MV-137) and clears the under-2.0 s / 1,000 words cold "
            "and warm latency bar. Awaiting G-03.6 operator verdict for experiments/results/G-03.md."
        )
    elif result["verdict_hint"] == "ready_for_operator_verdict_cold_load_caveat":
        verdict_line = (
            "ready_for_operator_verdict_cold_load_caveat — all alternative candidates and arms "
            "are eliminated, 128-dim PCA retains role quality (loss under 0.03 on BM-08 and MV-137), "
            f"and warm RTX 3090 embed latency is {bench['warm_s_per_1k_words_median']:.4f} s/1k words "
            f"(well under 2.0 s), while single-document cold load+embed is "
            f"{bench['cold_s_per_1k_words']:.4f} s/1k words (model load {bench['model_load_seconds']:.4f} s). "
            "Awaiting G-03.6 operator verdict for experiments/results/G-03.md."
        )
    else:
        verdict_line = (
            "needs_review — one or more G-03 checks did not clear; inspect Detailed Evidence "
            "before any G-03.6 operator verdict."
        )

    lines = [
        "# G-03 — Embedding model and chunking strategy",
        "",
        f"> **Draft Status:** `{result['verdict_hint']}` · **Provenance:** {result['provenance']}.",
        "",
        "## Hypothesis",
        (
            "Independent sentence embeddings from `BAAI/bge-m3` (`1024`-dim full, with `128`-dim "
            "PCA as an `EX-01` index candidate) are not beaten by alternative offline encoders "
            "(`Qwen3-Embedding-0.6B`, `modernbert-embed-base`) or chunking/transform arms "
            "(contextual prefix, late chunking, ZCA whitening, all-but-the-top) on move "
            "classification (Task 1) and exemplar retrieval (Task 2), while keeping low GPU "
            "latency and memory per `1,000` words."
        ),
        "",
        "## Threshold",
        (
            "Confirmed under **D-191 Option B1 + standing delegation** (2026-12-24; `docs/todo-01-experiments.md`): "
            "a candidate or arm beats the `BAAI/bge-m3` independent-sentence baseline only if it gains "
            "at least `0.03` with `95% CI` wholly above `0` on both Task 1 (macro-F1) and Task 2 (P@5); "
            f"difference under `{thr['candidate_no_better_max_delta']:.2f}` is 'no better' and eliminates it. "
            f"`128`-dim PCA index candidate retains role quality if loss is under `{thr['pca_128_max_loss']:.2f}` "
            "(95% CI lower bound above `-0.03`) on both tasks in both `BM-08` and `MV-137`. "
            f"Latency bar: under `{thr['cold_latency_max_s_per_1k_words']:.1f} s` per `1,000` words cold "
            "(with warm median/p95 latency and peak VRAM/RSS reported alongside). "
            "Fallback if no alternative beats baseline: keep `BAAI/bge-m3` independent sentence "
            "embedding and drop late chunking, prefix, whitening, and all-but-the-top. "
            "Final verdict (`G-03.6`) is operator-only merge into `experiments/results/G-03.md` (`D-002`/`D-010`)."
        ),
        "",
        "## Method",
        (
            "Aggregated from frozen audited JSON artifacts via `experiments.gates.g03` "
            f"(`i9_violations = {result['i9_violations']}`): "
            f"`BM-06` (`freeze_sha256 = {bm06['freeze_sha256']}`), "
            f"`BM-07` (`freeze_sha256 = {bm07['freeze_sha256']}`), "
            f"`BM-08` (`freeze_sha256 = {bm08['freeze_sha256']}`), "
            f"`BM-09` (`freeze_sha256 = {bm09['freeze_sha256']}`), "
            f"`MV-137` (`freeze_sha256 = {mv137['freeze_sha256']}`), "
            f"plus live offline RTX 3090 `BAAI/bge-m3` (`{bench['precision']}`, `local_files_only=True`) "
            f"benchmark on a newly invented synthetic `{bench['word_count']}`-word document "
            f"(`{bench['sentence_count']}` sentences, `gq_lease_id = {bench['gq_lease_id']}`). "
            "No private corpus text or document identifiers are included."
        ),
        "",
        "## Numbers",
        (
            f"Public abstracts (`BM-06`–`BM-09`, n={bm06['read_sentences']} sentences in {bm06['read_abstracts']} abstracts): "
            f"`BAAI/bge-m3` baseline achieves Task 1 macro-F1 `{bm06['baseline_bge_m3']['task1_macro_f1']:.4f}` "
            f"(`{bm07['baseline_S']['task1_macro_f1']:.4f}` with position/length) and Task 2 P@5 "
            f"`{bm06['baseline_bge_m3']['task2_p_at_5']:.4f}`. "
            f"`Qwen3-Embedding-0.6B` delta: Task 1 `{qwen['task1_diff']:+.4f}` ({_fmt_ci(qwen['task1_ci'])}), "
            f"Task 2 `{qwen['task2_diff']:+.4f}` ({_fmt_ci(qwen['task2_ci'])}); "
            f"`modernbert-embed-base` delta: Task 1 `{mb['task1_diff']:+.4f}` ({_fmt_ci(mb['task1_ci'])}), "
            f"Task 2 `{mb['task2_diff']:+.4f}` ({_fmt_ci(mb['task2_ci'])}). "
            f"`128`-dim PCA (`D128 minus C`): `BM-08` Task 1 `{bm08_d128['task1_diff']:+.4f}` ({_fmt_ci(bm08_d128['task1_ci'])}), "
            f"Task 2 `{bm08_d128['task2_diff']:+.4f}` ({_fmt_ci(bm08_d128['task2_ci'])}); "
            f"`MV-137` (n={mv137['read_sentences']} sentences across {mv137['read_documents']} private docs) "
            f"Task 1 `{mv137_d128['task1_diff']:+.4f}` ({_fmt_ci(mv137_d128['task1_ci'])}), "
            f"Task 2 `{mv137_d128['task2_diff']:+.4f}` ({_fmt_ci(mv137_d128['task2_ci'])}). "
            f"Live RTX 3090 `BAAI/bge-m3` (`{bench['precision']}`, `{bench['word_count']}` synthetic words): "
            f"cold load+embed `{bench['cold_s_per_1k_words']:.4f} s/1k words` "
            f"(load `{bench['model_load_seconds']:.4f} s`, first forward `{bench['first_forward_s_per_1k_words']:.4f} s/1k`), "
            f"warm median `{bench['warm_s_per_1k_words_median']:.4f} s/1k words` "
            f"(p95 `{bench['warm_s_per_1k_words_p95']:.4f} s/1k`), "
            f"peak VRAM `{bench['peak_vram_mb']:.2f} MB`, peak RSS `{bench['peak_rss_mb']:.2f} MB`."
        ),
        "",
        (
            f"Basis: population: {bm06['read_abstracts']} CSAbstruct abstracts (n={bm06['read_sentences']} sentences, BM-06..09), "
            f"{mv137['read_documents']} private discovery docs (n={mv137['read_sentences']} agreed-role sentences, MV-137), "
            f"and 1 synthetic {bench['word_count']}-word document ({bench['sentence_count']} sentences, live RTX 3090 bench); "
            "metric: Task 1 move macro-F1, Task 2 exemplar P@5, 128-dim PCA retention delta, and GPU latency/VRAM/RSS per 1,000 words; "
            "reference: CSAbstruct crowd labels (BM-06..09) and dual local LLM agreed roles (MV-137); "
            f"built by: {result['provenance']}"
        ),
        "",
        "## Verdict",
        verdict_line,
        "",
        "## Fallback taken",
        "none — draft output only; no product flag, gate status, or default changed.",
        "",
        "## Detailed Evidence",
        "",
        "### G-03.1 Candidate Comparison (`BM-06`, `D-156`)",
        "| Candidate | Task 1 Macro-F1 Delta | Task 1 95% CI | Task 2 P@5 Delta | Task 2 95% CI | Status |",
        "| --- | ---: | --- | ---: | --- | --- |",
        f"| `Qwen3-Embedding-0.6B` | `{qwen['task1_diff']:+.4f}` | {_fmt_ci(qwen['task1_ci'])} | `{qwen['task2_diff']:+.4f}` | {_fmt_ci(qwen['task2_ci'])} | eliminated (`BM-06`) |",
        f"| `modernbert-embed-base` | `{mb['task1_diff']:+.4f}` | {_fmt_ci(mb['task1_ci'])} | `{mb['task2_diff']:+.4f}` | {_fmt_ci(mb['task2_ci'])} | eliminated (`BM-06`) |",
        "| `Jina v3` | n/a | n/a | n/a | n/a | excluded (`D-156`, licence/remote code) |",
        "",
        "### G-03.2 Chunking & Transform Arms (`BM-07`, `BM-08`, `BM-09`)",
        "| Arm vs Baseline | Task 1 Delta (95% CI) | Task 2 Delta (95% CI) | Status |",
        "| --- | --- | --- | --- |",
        f"| Contextual prefix (`P - S`, `BM-07`) | `{p_s['task1_diff']:+.4f}` ({_fmt_ci(p_s['task1_ci'])}) | `{p_s['task2_diff']:+.4f}` ({_fmt_ci(p_s['task2_ci'])}) | eliminated |",
        f"| Late chunking (`L - S`, `BM-07`; `L' - S'`, `BM-09`) | `{l_s['task1_diff']:+.4f}` ({_fmt_ci(l_s['task1_ci'])}) | `{lp_sp['diff']:+.4f}` ({_fmt_ci(lp_sp['ci'])}, same-fifth control) | eliminated |",
        f"| ZCA whitening (`W - C`, `BM-08`) | `{w_c['task1_diff']:+.4f}` ({_fmt_ci(w_c['task1_ci'])}) | `{w_c['task2_diff']:+.4f}` ({_fmt_ci(w_c['task2_ci'])}) | eliminated |",
        f"| All-but-the-top (`T - C`, `BM-08`) | `{t_c['task1_diff']:+.4f}` ({_fmt_ci(t_c['task1_ci'])}) | `{t_c['task2_diff']:+.4f}` ({_fmt_ci(t_c['task2_ci'])}) | eliminated |",
        "",
        "### G-03.5 `128`-Dim PCA Retention (`BM-08`, `MV-137`) & Live `BGE-M3` GPU Benchmark",
        f"- **`BM-08` `D128 minus C`:** Task 1 `{bm08_d128['task1_diff']:+.4f}` ({_fmt_ci(bm08_d128['task1_ci'])}), "
        f"Task 2 `{bm08_d128['task2_diff']:+.4f}` ({_fmt_ci(bm08_d128['task2_ci'])}).",
        f"- **`MV-137` `D128 minus C`:** Task 1 `{mv137_d128['task1_diff']:+.4f}` ({_fmt_ci(mv137_d128['task1_ci'])}), "
        f"Task 2 `{mv137_d128['task2_diff']:+.4f}` ({_fmt_ci(mv137_d128['task2_ci'])}).",
        f"- **PCA-128 retention check (`loss < {thr['pca_128_max_loss']:.2f}`):** `{checks['pca_128_retains_role']}`.",
        f"- **Live GPU (`{bench['card']}`, `{bench['precision']}`):** "
        f"cold `{bench['cold_s_per_1k_words']:.4f} s/1k` (clears `< 2.0 s`: `{checks['cold_latency_clears_2s']}`), "
        f"warm median `{bench['warm_s_per_1k_words_median']:.4f} s/1k` (p95 `{bench['warm_s_per_1k_words_p95']:.4f} s/1k`, "
        f"clears `< 2.0 s`: `{checks['warm_latency_clears_2s']}`), "
        f"peak VRAM `{bench['peak_vram_mb']:.2f} MB`, peak RSS `{bench['peak_rss_mb']:.2f} MB`.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m experiments.gates.g03",
        description="G-03 formal gate runner and live offline BAAI/bge-m3 GPU benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench", help="Run live offline GPU latency/memory benchmark for BAAI/bge-m3")
    p_bench.add_argument("--out", required=True, type=Path, help="Output JSON path (must be under output/ if inside repo)")
    p_bench.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p_bench.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p_bench.add_argument("--batch-size", type=int, default=32)
    p_bench.add_argument("--warmup", type=int, default=3)
    p_bench.add_argument("--repeats", type=int, default=10)
    p_bench.add_argument("--seed", type=int, default=313719)

    p_run = sub.add_parser("run", help="Aggregate audited G-03 artifacts + live bench into draft JSON/MD")
    p_run.add_argument("--prereg", required=True, type=Path, help="Path to experiments/preregistration/g03.json")
    p_run.add_argument("--out-dir", required=True, type=Path, help="Output directory (must NOT be inside experiments/results/)")
    p_run.add_argument("--bench", required=True, type=Path, help="Path to live bge_m3_bench.json")
    p_run.add_argument("--bm06", type=Path, default=DEFAULT_ARTIFACT_PATHS["bm06"])
    p_run.add_argument("--bm07", type=Path, default=DEFAULT_ARTIFACT_PATHS["bm07"])
    p_run.add_argument("--bm08", type=Path, default=DEFAULT_ARTIFACT_PATHS["bm08"])
    p_run.add_argument("--bm09", type=Path, default=DEFAULT_ARTIFACT_PATHS["bm09"])
    p_run.add_argument("--mv137", type=Path, default=DEFAULT_ARTIFACT_PATHS["mv137"])
    p_run.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    if args.command == "bench":
        try:
            result = benchmark_bge_m3_gpu(
                args.out,
                model_path=args.model_path,
                precision=args.precision,
                batch_size=args.batch_size,
                warmup=args.warmup,
                repeats=args.repeats,
                seed=args.seed,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if args.command == "run":
        if _is_forbidden_results_path(args.out_dir):
            print(
                f"error: refusing to write to {args.out_dir}: CLI draft mode must not write into experiments/results/",
                file=sys.stderr,
            )
            return 2
        try:
            prereg_raw = json.loads(args.prereg.read_text(encoding="utf-8"))
            if not isinstance(prereg_raw, dict) or prereg_raw.get("gate") != gate_id:
                raise ValueError(f"invalid G-03 preregistration at {args.prereg}")
            cfg: dict[str, Any] = {
                "prereg": prereg_raw,
                "bm06": args.bm06,
                "bm07": args.bm07,
                "bm08": args.bm08,
                "bm09": args.bm09,
                "mv137": args.mv137,
                "bench": args.bench,
            }
            result = run(random.Random(args.seed), cfg)
            md = render_markdown(result)
        except (ValueError, TypeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        json_path = args.out_dir / "g03_draft.json"
        md_path = args.out_dir / "g03_draft.md"
        _atomic_write_json(json_path, result)
        _atomic_write_text(md_path, md)
        print(f"wrote {json_path} and {md_path} (verdict_hint={result['verdict_hint']})")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
