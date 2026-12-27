"""Live offline/local-only 3-arm G-02.3 steering pilot (R313 / A789).

Connects:
- ``EX-01``/``EX-02``/``EX-03``: ``analysis/exemplar_index.py`` (``128``-dim
  document-centered PCA ``fit_pca_projection`` + ``ExemplarIndex``) built
  strictly from the ``31`` PT-01 train-split public open-license OOD-01 docs in
  ``/work/embed-write/output/distill-r313/``.
- ``GE-01``..``GE-06``: ``generation/context.py``, ``generation/exemplars.py``,
  ``generation/llm_client.py`` (``LLMClient``), ``generation/propose.py``
  (``propose``), and ``generation/run_record.py`` (reproducibility).
- ``VF-01``..``VF-10``: ``service/verify_panel.py`` (``VerificationPanel``,
  ``AXIS_ORDER``) and ``service/proposal_rerank.py`` (``rerank_proposal``).

Compares three ``G-02.3`` arms on ``12`` deterministically sampled held-out
public OOD-01 passages (seed-pinned, stratified across move labels, zero
overlap with train documents):
- **Arm A (``plain``):** ``GE-01`` passage + section + move instruction,
  ``0`` exemplars (``n_candidates=2``).
- **Arm B (``exemplars``):** Arm A + ``EX-02``/``EX-03`` retrieved ``128``-dim
  document-centered PCA exemplars (``limit=3``, ``max_per_document=1``,
  asserting ``0`` same-doc leaks, ``n_candidates=2``).
- **Arm C (``exemplars_critic``):** Arm B candidates scored through
  ``VF-01``..``VF-10`` verification (``VF-03`` literal support/numbers,
  ``VF-06`` length delta, ``VF-07`` panel with gated axes marked
  ``not_available`` per ``I6``) and ordered by ``VF-09``
  ``service/proposal_rerank.py`` critic rerank (zero aggregate quality score
  per ``I8``/``VF-10``).

Invariants upheld:
- **I4 / I6:** unwired by design in live server/editor UI; ``analysis/signals.py``
  and default-OFF flags untouched (``0`` default signals enabled); gated axes
  remain ``status="not_available"``.
- **I8 / VF-10:** zero aggregate quality, coherence, or ranking scores anywhere.
- **I9:** stdlib-only at module top level (zero top-level ``numpy``,
  ``onnxruntime``, ``torch``, ``transformers``, ``scipy``, ``sklearn``);
  local-only gateway URL guard (loopback by default, optional RFC1918 local LAN
  opt-in, proxies disabled, redirects disabled, 4 MiB response cap); public
  open-license OOD-01 data only, ``$0.00`` USD, zero private corpus/annotations/
  ``test_half``/edit-log access.
- **Attribution:** all figures are explicitly labelled **LLM-built / public-OOD
  provisional** (``expert_count = 0``, ``$0.00`` USD, not a ``G-02`` gate verdict).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from analysis.exemplar_index import (
    DEFAULT_PCA_DIMS,
    ExemplarIndex,
    IndexedPassage,
    fit_pca_projection,
)
from analysis.label_store import CandidateLabelStore
from analysis.register_profile import (
    GenreRegisterProfile,
    StyleSample,
    build_genre_profile,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR, default_flags
from analysis.training_set import build_training_set, load_document_map
from generation.candidates import remove_near_duplicates
from generation.context import Passage, Section, build_context
from generation.exemplars import Exemplar
from generation.llm_client import LLMClient
from generation.propose import Proposal, propose
from generation.run_record import (
    GenerationRunRecord,
    SamplingParams,
    compute_run_id,
    from_json,
    replay,
    to_json,
)
from service.move_check import LAYER_PROVISIONAL, MovePrediction, move_axis_entry
from service.proposal_rerank import rerank_proposal
from service.register_fit_check import register_fit_axis_entry
from service.vectors import Level, LevelVector, cosine
from service.verify_panel import AXIS_ORDER, VerificationPanel, build_panel

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/g02-3arm-pilot-r313")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_ONNX_NAME = "r313-mlp-candidate.onnx"
DEDUP_EMBEDDER_CHOICES: tuple[str, ...] = ("hashed", "bge_m3")
FAST_CLASSIFIER_CHOICES: tuple[str, ...] = ("onnx", "modernbert-hf")
DEVICE_CHOICES: tuple[str, ...] = ("cuda", "cpu")
DEFAULT_LOOPBACK_URL = "http://127.0.0.1:9292/v1"
DEFAULT_LAN_GATEWAY_URL = "http://192.168.0.94:9292/v1"
MAIN_ENV_FILE = Path("/work/embed-write/.env")
GPUQUEUE_ENV_FILE = Path("/work/gpuqueue/.env")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`])")

DEFAULT_TIMEOUT_S = 120.0
GATED_AXES: tuple[str, ...] = (
    "Move preserved",
    "Meaning preserved",
    "Register fit",
    "Grammar",
)

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_THINK_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LEADING_NUM_RE = re.compile(
    r"^\s*(?:(?:section|chapter|part)\s+)?(?:[0-9]+(?:\.[0-9]+)*|[ivxlcdm]+)(?:[\s.:)\-]+|$)",
    re.IGNORECASE,
)

_SECTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abstract", ("abstract", "summary")),
    ("introduction", ("introduction", "intro", "overview", "motivation")),
    ("background", ("related work", "background", "literature", "prior work", "preliminar")),
    (
        "methods",
        (
            "method",
            "approach",
            "model",
            "algorithm",
            "formulation",
            "setup",
            "design",
            "framework",
            "architecture",
            "theory",
            "analysis",
            "proof",
            "identifiability",
        ),
    ),
    (
        "results",
        ("result", "experiment", "evaluation", "empirical", "finding", "benchmark", "ablation"),
    ),
    ("discussion", ("discussion", "implication", "limitation", "future work")),
    ("conclusion", ("conclusion", "concluding", "closing")),
    ("appendix", ("appendix", "supplement")),
)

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
FORBIDDEN_USE_VALUES: frozenset[str] = frozenset({"test_half", "private", "locked", "corpus"})
FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset({"private", "corpus", "expert", "human"})
ALLOWED_LABEL_SOURCES: frozenset[str] = frozenset({"llm_consensus", "slow_layer"})
FORBIDDEN_I8_KEY_RE = re.compile(
    r"(?:aggregate|overall|combined|composite|total)_?score"
    r"|score_?(?:sum|total|mean|avg)|weighted_(?:sum|score)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PilotPassageCase:
    """One held-out public-OOD or synthetic passage case for 3-arm steering."""

    case_id: str
    document_id: str
    genre: str
    section_type: str
    move: str
    level: str
    passage_id: str
    section: Section
    vector: tuple[float, ...]
    area: str


@dataclass(frozen=True)
class ThreeArmDataset:
    """Train-only PCA ExemplarIndex + disjoint held-out passage cases."""

    train_docs: frozenset[str]
    held_out_docs: frozenset[str]
    pca_index: ExemplarIndex
    pca_dims: int
    train_passages_indexed: int
    held_out_doc_means: Mapping[str, tuple[float, ...]]
    all_held_out_cases: tuple[PilotPassageCase, ...]
    cases: tuple[PilotPassageCase, ...]
    input_digests: Mapping[str, str]
    train_register_profiles: Mapping[str, GenreRegisterProfile] = field(default_factory=dict)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise ValueError(f"LLM endpoint redirects are disabled (HTTP {code})")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse private paths or inputs outside an output/ directory (invariant I9)."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused public input path {path}: contains forbidden private token {bad_tok!r}"
        )
    parent_parts_lower = [p.lower() for p in resolved.parent.parts]
    if "output" not in parent_parts_lower:
        raise ValueError(
            f"Refused public input path {path}: input must reside under an output/ directory"
        )
    if not resolved.is_file():
        raise ValueError(f"Public input file does not exist: {resolved}")
    return resolved


def validate_public_dir_path(path: Path | str) -> Path:
    """Refuse private paths or model directories outside an output/ directory (I9)."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused public model dir {path}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"Refused public model dir {path}: directory must reside under an output/ directory"
        )
    if not resolved.is_dir():
        raise ValueError(f"Public model directory does not exist: {resolved}")
    return resolved


def validate_safe_out_dir(out_dir: Path | str) -> Path:
    """Refuse tracked repository output paths outside output/ or private paths."""
    resolved = Path(out_dir).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused output path {out_dir}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"Refused output path inside tracked repository outside output/: {resolved}"
                )
    return resolved


def validate_local_gateway_url(base_url: str, *, allow_lan: bool = False) -> str:
    """Validate local-only gateway URL: loopback by default, optional RFC1918 LAN opt-in.

    Public/remote hosts, embedded credentials, query/fragment components, and
    IPv4-mapped IPv6 addresses (``::ffff:127.0.0.1``) are always refused.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Gateway URL must be a non-empty string")
    if any(c.isspace() or ord(c) < 32 for c in base_url):
        raise ValueError("Gateway URL must not contain whitespace or control characters")
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid gateway URL") from exc
    if (
        parts.scheme not in ("http", "https")
        or not host
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "?" in base_url
        or "#" in base_url
    ):
        raise ValueError(
            "Gateway URL must be HTTP(S) without credentials, query, or fragment"
        )

    normalized_host = "127.0.0.1" if host.lower() == "localhost" else host.lower()
    try:
        addr = ipaddress.ip_address(normalized_host)
    except ValueError:
        raise ValueError(
            "Refused non-loopback/remote gateway URL (invariant I9 local-only)"
        ) from None

    if getattr(addr, "ipv4_mapped", None) is not None:
        raise ValueError("Refused IPv4-mapped IPv6 gateway URL (invariant I9)")

    is_loopback = addr.is_loopback
    is_rfc1918 = isinstance(addr, ipaddress.IPv4Address) and any(
        addr in net for net in _RFC1918_NETWORKS
    )
    if not is_loopback and not (allow_lan is True and is_rfc1918):
        raise ValueError(
            "Refused non-loopback gateway URL without explicit local-LAN opt-in (invariant I9)"
        )

    authority = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    if port is not None:
        authority += f":{port}"
    return urlunsplit((parts.scheme, authority, parts.path.rstrip("/"), "", ""))


def read_local_llm_api_key(api_key: str | None = None) -> str:
    """Read optional LOCAL_LLM_API_KEY / LLAMASWAP_API_KEY for local LAN llama-swap.

    Never echoes or persists the value; reads only LOCAL_LLM_API_KEY from
    /work/embed-write/.env or LLAMASWAP_API_KEY from /work/gpuqueue/.env.
    """
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    for env_var in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    for env_path, key_name in (
        (MAIN_ENV_FILE, "LOCAL_LLM_API_KEY"),
        (GPUQUEUE_ENV_FILE, "LLAMASWAP_API_KEY"),
    ):
        if env_path.is_file():
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and not key.startswith("#") and key.strip() == key_name:
                    token = value.strip().strip("\"'")
                    if token:
                        return token
    return ""


class LocalGatewayLLMClient:
    """GE-04 ``LLMClient`` adapter with strict I9 local-only URL guard and auth header."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        allow_lan: bool = False,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: Callable[[Request], Any] | None = None,
    ) -> None:
        normalized = validate_local_gateway_url(base_url, allow_lan=allow_lan)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a positive number")

        self._base_url = normalized
        self._api_key = read_local_llm_api_key(api_key)
        self._timeout_s = float(timeout_s)
        self._inner_transport = transport
        self.call_latencies_ms: list[float] = []

        def _guarded_transport(req: Request) -> Any:
            if self._api_key:
                req.add_header("Authorization", f"Bearer {self._api_key}")
            if self._inner_transport is not None:
                return self._inner_transport(req)
            opener = build_opener(ProxyHandler({}), _NoRedirect())
            return opener.open(req, timeout=self._timeout_s)

        self._client = LLMClient(
            normalized,
            model.strip(),
            allow_remote=allow_lan,
            transport=_guarded_transport,
        )

    @property
    def model(self) -> str:
        return self._client.model

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        t0 = time.perf_counter()
        raw_text = self._client.complete(prompt, sampling)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.call_latencies_ms.append(round(elapsed_ms, 4))
        cleaned = _THINK_RE.sub("", raw_text).strip()
        if not cleaned:
            raise ValueError("Empty LLM proposal content after stripping thinking tags")
        return cleaned


class HashedVectorEmbedder:
    """Deterministic stdlib-only offline embedder returning ``LevelVector`` instances."""

    def __init__(self, *, dim: int = 128, level: Level = Level.BLOCK) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 8:
            raise ValueError("dim must be an integer >= 8")
        if not isinstance(level, Level):
            raise TypeError("level must be a Level")
        self._dim = dim
        self._level = level

    def _embed_one(self, text: str) -> LevelVector:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        counts = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[str] = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        compact = " ".join(tokens)
        for i in range(max(0, len(compact) - 2)):
            features.append(f"c:{compact[i : i + 3]}")
        if not features:
            counts[0] = 1.0
        else:
            for feat in features:
                digest = hashlib.sha256(feat.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self._dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                counts[bucket] += sign
        norm = math.sqrt(math.fsum(v * v for v in counts))
        if norm == 0.0:
            counts[0] = 1.0
            norm = 1.0
        return LevelVector(self._level, tuple(v / norm for v in counts))

    def __call__(self, texts: list[str]) -> list[LevelVector]:
        return [self._embed_one(text) for text in texts]


class BgeM3DenseEmbedder:
    """Lazy-loading offline local BGE-M3 GPU embedder emitting ``LevelVector`` (I2/I9).

    Defers all ``torch`` and ``transformers`` imports until first ``__call__``
    so module import remains stdlib-only (invariant I9). Enforces
    ``local_files_only=True`` and ``HF_HUB_OFFLINE=1`` for strict offline use.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_BGE_M3_MODEL_ID,
        level: Level = Level.BLOCK,
        precision: str = "bf16",
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(level, Level):
            raise TypeError("level must be a Level")
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"unsupported precision {precision!r}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 16:
            raise ValueError("max_length must be an integer >= 16")
        self._model_id = model_id.strip()
        self._level = level
        self._precision = precision
        self._batch_size = batch_size
        self._max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: Any = None
        self._card_name: str = ""
        self._load_s: float = 0.0
        self._infer_s: float = 0.0
        self._peak_vram_mb: float = 0.0
        self._dim: int = 0
        self._calls: int = 0
        self._texts_embedded: int = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"

        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for BgeM3DenseEmbedder")
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(self._model_id, local_files_only=True)
        model = AutoModel.from_pretrained(self._model_id, local_files_only=True)
        model = model.to(device)
        model.eval()
        self._load_s = round(time.perf_counter() - t0, 4)
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        self._card_name = torch.cuda.get_device_name(device)

    def embed_with_level(
        self, texts: Sequence[str], *, level: Level
    ) -> list[LevelVector]:
        if not isinstance(level, Level):
            raise TypeError("level must be a Level")
        if not texts:
            return []
        self._ensure_loaded()
        import torch
        import torch.nn.functional as F

        use_bf16 = self._precision == "bf16"
        vectors: list[LevelVector] = []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                batch_texts = [str(t) for t in texts[start : start + self._batch_size]]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                encoded = {
                    k: v.to(self._device, non_blocking=True) for k, v in encoded.items()
                }
                cast_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with cast_ctx:
                    outputs = self._model(**encoded)
                cls_emb = outputs.last_hidden_state[:, 0].float()
                norm_emb = F.normalize(cls_emb, p=2, dim=-1)
                for row in norm_emb.cpu().tolist():
                    vectors.append(LevelVector(level, tuple(float(x) for x in row)))
        torch.cuda.synchronize(self._device)
        self._infer_s = round(self._infer_s + (time.perf_counter() - t0), 4)
        self._peak_vram_mb = round(
            max(
                self._peak_vram_mb,
                float(torch.cuda.max_memory_allocated(self._device)) / (1024.0**2),
            ),
            2,
        )
        self._calls += 1
        self._texts_embedded += len(texts)
        if vectors and self._dim == 0:
            self._dim = len(vectors[0].values)
        return vectors

    def __call__(self, texts: list[str]) -> list[LevelVector]:
        return self.embed_with_level(texts, level=self._level)

    def close(self) -> None:
        if self._model is not None:
            import torch

            del self._model, self._tokenizer
            self._model = None
            self._tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def telemetry(self) -> dict[str, Any]:
        return {
            "model_id": self._model_id,
            "dim": self._dim,
            "precision": self._precision,
            "device": str(self._device) if self._device is not None else "unloaded",
            "card": self._card_name,
            "load_s": self._load_s,
            "infer_s": self._infer_s,
            "peak_vram_mb": self._peak_vram_mb,
            "batch_size": self._batch_size,
            "calls": self._calls,
            "texts_embedded": self._texts_embedded,
        }


def build_dedup_embedder(
    kind: str = "hashed",
    *,
    level: Level = Level.BLOCK,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    bge_precision: str = "bf16",
    bge_batch_size: int = 32,
) -> HashedVectorEmbedder | BgeM3DenseEmbedder:
    """Dispatch deduplication embedder ('hashed' default or opt-in 'bge_m3')."""
    if kind == "hashed":
        return HashedVectorEmbedder(dim=128, level=level)
    if kind == "bge_m3":
        return BgeM3DenseEmbedder(
            model_id=bge_model_id,
            level=level,
            precision=bge_precision,
            batch_size=bge_batch_size,
        )
    raise ValueError(
        f"Unsupported dedup_embedder {kind!r}; expected one of {DEDUP_EMBEDDER_CHOICES!r}"
    )


def _validate_level_vectors(
    vectors: Sequence[LevelVector],
    *,
    expected_level: Level,
    expected_count: int,
    label: str,
) -> None:
    if len(vectors) != expected_count:
        raise ValueError(
            f"{label}: expected {expected_count} vectors, got {len(vectors)}"
        )
    for idx, vec in enumerate(vectors):
        if not isinstance(vec, LevelVector):
            raise TypeError(
                f"{label}[{idx}]: expected LevelVector, got {type(vec).__name__}"
            )
        if vec.level is not expected_level:
            raise ValueError(
                f"I2 violation in {label}[{idx}]: expected level {expected_level.value!r}, "
                f"got {vec.level.value!r}"
            )


def compare_dedup_embedders(
    candidate_batches: Sequence[Sequence[str]],
    *,
    cutoff: float = 0.95,
    hashed_embed: Callable[[list[str]], list[LevelVector]] | None = None,
    dense_embed: Callable[[list[str]], list[LevelVector]],
) -> dict[str, Any]:
    """Compare hashed vs dense Level.BLOCK candidate deduplication and pairwise cosines."""
    h_embed = (
        hashed_embed
        if hashed_embed is not None
        else HashedVectorEmbedder(dim=128, level=Level.BLOCK)
    )

    def _eval_one(
        name: str, embed_fn: Callable[[list[str]], list[LevelVector]]
    ) -> dict[str, Any]:
        raw_total = 0
        dropped_total = 0
        kept_total = 0
        cosines: list[float] = []
        for batch in candidate_batches:
            items = list(batch)
            if not items:
                continue
            vecs = embed_fn(items)
            _validate_level_vectors(
                vecs,
                expected_level=Level.BLOCK,
                expected_count=len(items),
                label=f"{name}_dedup",
            )
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    cosines.append(round(float(cosine(vecs[i], vecs[j])), 6))
            kept = remove_near_duplicates(items, vecs, cutoff)
            raw_total += len(items)
            kept_total += len(kept)
            dropped_total += len(items) - len(kept)
        dedup_rate = round(dropped_total / raw_total, 4) if raw_total > 0 else 0.0
        return {
            "embedder": name,
            "level": Level.BLOCK.value,
            "raw_candidates_total": raw_total,
            "dropped_near_duplicates_total": dropped_total,
            "kept_candidates_total": kept_total,
            "deduplication_rate": dedup_rate,
            "pairwise_cosine_pairs": len(cosines),
            "pairwise_cosine": _summarize_numbers(cosines),
        }

    return {
        "cutoff": cutoff,
        "batches_evaluated": len(candidate_batches),
        "hashed": _eval_one("hashed", h_embed),
        "dense": _eval_one("bge_m3", dense_embed),
    }


def _segment_sentences_deterministic(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return parts if parts else [stripped]


def _build_train_block_register_profiles(
    train_passages: Sequence[IndexedPassage],
    *,
    min_support: int = 3,
) -> dict[str, GenreRegisterProfile]:
    """Build train-only RG-01 GenreRegisterProfile per genre at level='block' (I2)."""
    by_genre: dict[str, list[StyleSample]] = {}
    for p in train_passages:
        by_genre.setdefault(p.genre, []).append(
            StyleSample(
                document_id=p.document_id,
                genre=p.genre,
                move=p.move,
                level="block",
                vector=p.vector,
            )
        )
    profiles: dict[str, GenreRegisterProfile] = {}
    for genre, samples in sorted(by_genre.items()):
        profiles[genre] = build_genre_profile(
            samples, genre=genre, level="block", min_support=min_support
        )
    return profiles


def _build_onnx_sentence_move_predictor(
    onnx_path: Path,
    *,
    sentence_embed: Callable[[Sequence[str]], list[LevelVector]],
) -> Callable[[str, str], MovePrediction]:
    """Lazily load CPU ONNX move classifier (r313-mlp-candidate.onnx) at Level.SENTENCE."""
    resolved = validate_public_input_path(onnx_path)
    from analysis.onnx_export import OnnxClassifier

    clf = OnnxClassifier.load(resolved, intra_op_num_threads=1)
    source_tag = f"onnx:{resolved.stem}"

    def _predict(candidate_text: str, _intended_move: str) -> MovePrediction:
        sentences = _segment_sentences_deterministic(candidate_text)
        if not sentences:
            sentences = [candidate_text]
        sent_vecs = sentence_embed(sentences)
        _validate_level_vectors(
            sent_vecs,
            expected_level=Level.SENTENCE,
            expected_count=len(sentences),
            label="onnx_sentence_embed",
        )
        votes: Counter[str] = Counter()
        confs_by_move: dict[str, list[float]] = {}
        for vec in sent_vecs:
            label, conf, _probs = clf.predict_one(vec, level="sentence")
            votes[label] += 1
            confs_by_move.setdefault(label, []).append(float(conf))
        winning_move = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        mean_conf = statistics.fmean(confs_by_move[winning_move])
        return MovePrediction(
            move=winning_move,
            confidence=min(1.0, max(0.0, float(mean_conf))),
            layer=LAYER_PROVISIONAL,
            source=source_tag,
        )

    return _predict


def _build_modernbert_sentence_move_predictor(
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    *,
    device: str = "cuda",
    scorer: Any | None = None,
    operating_point: str = "strict_5pct",
) -> Callable[[str, str], MovePrediction]:
    """Lazily load ModernBertFastPathScorer (bf16 SDPA) for sentence-level VF-01 moves (I9).

    Imports ``ModernBertFastPathScorer``, ``SectionNode``, and ``torch`` ONLY inside
    this function body so Gate Python module import remains strictly stdlib-only.
    """
    if device not in DEVICE_CHOICES:
        raise ValueError(
            f"Unsupported device {device!r}; expected one of {DEVICE_CHOICES!r}"
        )

    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    owns_scorer = scorer is None
    torch_mod: Any = None
    resolved_dir: Path | None = None
    if owns_scorer:
        resolved_dir = validate_public_dir_path(hf_model_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"
        import torch as torch_mod

        if device == "cuda" and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
            torch_mod.cuda.reset_peak_memory_stats()
        precision = "bf16" if device == "cuda" else "fp32"
        active_scorer: Any = ModernBertFastPathScorer(
            resolved_dir,
            device=device,
            precision=precision,
            operating_point=operating_point,
            warmup_passes=1 if device == "cuda" else 0,
        )
    else:
        active_scorer = scorer

    model_version = str(getattr(active_scorer, "model_version", "modernbert-hf:stub"))
    source_tag = f"modernbert-hf:{model_version}"
    state: dict[str, Any] = {
        "calls": 0,
        "sentences_scored": 0,
        "infer_s": 0.0,
        "peak_vram_mb": 0.0,
        "card": "",
    }
    if torch_mod is not None and device == "cuda" and torch_mod.cuda.is_available():
        state["card"] = str(torch_mod.cuda.get_device_name(0))
        state["peak_vram_mb"] = round(
            float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2), 2
        )

    def _predict(candidate_text: str, _intended_move: str) -> MovePrediction:
        sentences = _segment_sentences_deterministic(candidate_text)
        if not sentences:
            sentences = [candidate_text]
        call_idx = state["calls"]
        nodes = [
            SectionNode(
                node_id=f"g02_mb_{call_idx}_s{i}",
                text=sent,
                paragraph_id="p0",
            )
            for i, sent in enumerate(sentences)
        ]
        t0 = time.perf_counter()
        preds = active_scorer.score_section(
            f"g02_mb_{call_idx}",
            nodes,
            section_heading="",
            live=False,
        )
        if torch_mod is not None and device == "cuda" and torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
            state["peak_vram_mb"] = round(
                max(
                    float(state["peak_vram_mb"]),
                    float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2),
                ),
                2,
            )
        state["infer_s"] = round(float(state["infer_s"]) + (time.perf_counter() - t0), 4)
        state["calls"] = call_idx + 1
        state["sentences_scored"] = int(state["sentences_scored"]) + len(sentences)

        votes: Counter[str] = Counter()
        confs_by_move: dict[str, list[float]] = {}
        for node in nodes:
            bp = preds.get(node.node_id)
            if bp is None:
                continue
            label = str(bp.role_label)
            conf = float(bp.role_confidence)
            votes[label] += 1
            confs_by_move.setdefault(label, []).append(conf)
        if not votes:
            raise ValueError("ModernBertFastPathScorer returned no sentence predictions")
        winning_move = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        mean_conf = statistics.fmean(confs_by_move[winning_move])
        return MovePrediction(
            move=winning_move,
            confidence=min(1.0, max(0.0, float(mean_conf))),
            layer=LAYER_PROVISIONAL,
            source=source_tag,
        )

    def _telemetry() -> dict[str, Any]:
        return {
            "fast_classifier": "modernbert-hf",
            "model_dir": str(resolved_dir) if resolved_dir is not None else "injected_stub",
            "model_version": model_version,
            "operating_point": str(getattr(active_scorer, "operating_point", operating_point)),
            "device": str(getattr(active_scorer, "device", device)),
            "precision": str(getattr(active_scorer, "precision", "bf16" if device == "cuda" else "fp32")),
            "card": state["card"],
            "load_s": round(float(getattr(active_scorer, "model_load_seconds", 0.0)), 4),
            "infer_s": state["infer_s"],
            "peak_vram_mb": state["peak_vram_mb"],
            "calls": state["calls"],
            "sentences_scored": state["sentences_scored"],
        }

    def _close() -> None:
        nonlocal active_scorer
        if owns_scorer:
            if hasattr(active_scorer, "clear_cache"):
                active_scorer.clear_cache()
            active_scorer = None
            if torch_mod is not None and device == "cuda" and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    _predict.telemetry = _telemetry  # type: ignore[attr-defined]
    _predict.close = _close  # type: ignore[attr-defined]
    return _predict


def run_provisional_critic_ablation(
    *,
    case_items: Sequence[Mapping[str, Any]],
    block_embed: Callable[[list[str]], list[LevelVector]],
    move_predictor: Callable[[str, str], MovePrediction],
    register_profiles: Mapping[str, GenreRegisterProfile],
    meaning_threshold: float = 0.5,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run opt-in offline VF-01/VF-04/VF-09 provisional critic-rerank ablation (I6/I8).

    Strictly offline ablation ONLY: asserts default-OFF I6 gating remains intact
    (``i6_default_enabled_signals == 0`` and ``require_gate=True`` returns
    ``status="not_available"``) and zero aggregate score keys exist (I8/VF-10).
    """
    flags = default_flags()
    default_enabled_signals = sum(1 for f in flags.values() if f.enabled)
    if default_enabled_signals != 0:
        raise ValueError(
            f"I6 violation: expected 0 default-enabled signals, got {default_enabled_signals}"
        )

    # Verify default-OFF I6 gate enforcement before running offline ablation.
    i6_default_gate_off_verified = False
    if case_items:
        probe = case_items[0]
        probe_move = str(probe["move"])
        probe_genre = str(probe["genre"])
        probe_cands = list(probe["candidates"])
        probe_orig = str(probe["original_text"])
        if probe_cands:
            gated_move = move_axis_entry(
                probe_cands[0],
                intended_move=probe_move,
                classifier_fn=lambda _t: move_predictor(probe_cands[0], probe_move),
                results_dir=results_dir,
                require_gate=True,
            )
            probe_profile = register_profiles.get(probe_genre)
            probe_vecs = block_embed([probe_orig, probe_cands[0]])
            _validate_level_vectors(
                probe_vecs,
                expected_level=Level.BLOCK,
                expected_count=2,
                label="ablation_i6_probe",
            )
            gated_reg = register_fit_axis_entry(
                probe_profile,
                level="block",
                move=probe_move,
                original_vector=probe_vecs[0].values,
                candidate_vector=probe_vecs[1].values,
                node_id=f"{probe['case_id']}:i6_probe",
                results_dir=results_dir,
                require_gate=True,
            )
            if gated_move.status != "not_available" or gated_reg.status != "not_available":
                raise ValueError(
                    "I6 violation: require_gate=True did not return status='not_available'"
                )
            i6_default_gate_off_verified = True

    evaluated_requests = 0
    top_1_shifts = 0
    multi_candidate_requests = 0
    multi_candidate_top_1_shifts = 0
    top_1_preserved_before_rerank = 0
    top_1_preserved_after_rerank = 0
    gate_active_requests = 0
    hidden_candidates_total = 0
    rerank_overhead_ms: list[float] = []
    classifier_latency_ms: list[float] = []

    vf01_evaluated = 0
    vf01_preserved = 0
    vf01_confidences: list[float] = []
    vf01_predicted_moves: Counter[str] = Counter()

    vf04_evaluated = 0
    vf04_improved = 0
    vf04_dist_before: list[float] = []
    vf04_dist_after: list[float] = []
    vf04_improvements: list[float] = []

    ablation_cases: list[dict[str, Any]] = []

    for item in case_items:
        case_id = str(item["case_id"])
        genre = str(item["genre"])
        move = str(item["move"])
        original_text = str(item["original_text"])
        candidates = tuple(str(c) for c in item["candidates"])
        record = item["record"]
        dropped_count = int(item.get("dropped_count", 0))
        if not candidates:
            continue

        all_vecs = block_embed([original_text, *candidates])
        _validate_level_vectors(
            all_vecs,
            expected_level=Level.BLOCK,
            expected_count=1 + len(candidates),
            label=f"ablation_block_embed:{case_id}",
        )
        orig_vec = all_vecs[0]
        cand_vecs = all_vecs[1:]
        reg_profile = register_profiles.get(genre)

        panels: list[VerificationPanel] = []
        cand_move_flags: list[bool | None] = []
        cand_pred_moves: list[str | None] = []
        cand_move_confs: list[float | None] = []
        cand_reg_dists: list[float | None] = []
        for idx, (cand, c_vec) in enumerate(zip(candidates, cand_vecs, strict=True)):
            t_clf0 = time.perf_counter()
            move_entry = move_axis_entry(
                cand,
                intended_move=move,
                classifier_fn=lambda text, m=move: move_predictor(text, m),
                results_dir=results_dir,
                require_gate=False,
            )
            classifier_latency_ms.append(round((time.perf_counter() - t_clf0) * 1000.0, 4))
            reg_entry = register_fit_axis_entry(
                reg_profile,
                level="block",
                move=move,
                original_vector=orig_vec.values,
                candidate_vector=c_vec.values,
                node_id=f"{case_id}:cand{idx}",
                results_dir=results_dir,
                require_gate=False,
            )
            axis_entries: dict[str, Any] = {
                "Move preserved": move_entry,
                "Register fit": reg_entry,
            }
            panels.append(build_panel(original_text, cand, axis_entries=axis_entries))

            if move_entry.status == "ok" and isinstance(move_entry.value, dict):
                vf01_evaluated += 1
                pres = bool(move_entry.value.get("preserved"))
                if pres:
                    vf01_preserved += 1
                cand_move_flags.append(pres)
                conf = move_entry.value.get("confidence")
                if isinstance(conf, (int, float)) and not isinstance(conf, bool):
                    vf01_confidences.append(float(conf))
                    cand_move_confs.append(round(float(conf), 6))
                else:
                    cand_move_confs.append(None)
                pred_m = move_entry.value.get("predicted_move")
                if isinstance(pred_m, str):
                    vf01_predicted_moves[pred_m] += 1
                    cand_pred_moves.append(pred_m)
                else:
                    cand_pred_moves.append(None)
            else:
                cand_move_flags.append(None)
                cand_pred_moves.append(None)
                cand_move_confs.append(None)

            if reg_entry.status == "ok" and isinstance(reg_entry.value, dict):
                vf04_evaluated += 1
                db = reg_entry.value.get("distance_before")
                da = reg_entry.value.get("distance_after")
                imp = reg_entry.value.get("improvement")
                if isinstance(db, (int, float)) and not isinstance(db, bool):
                    vf04_dist_before.append(float(db))
                if isinstance(da, (int, float)) and not isinstance(da, bool):
                    vf04_dist_after.append(float(da))
                    cand_reg_dists.append(round(float(da), 6))
                else:
                    cand_reg_dists.append(None)
                if isinstance(imp, (int, float)) and not isinstance(imp, bool):
                    vf04_improvements.append(float(imp))
                    if float(imp) > 0.0:
                        vf04_improved += 1
            else:
                cand_reg_dists.append(None)

        prop = Proposal(
            record=record,
            candidates=candidates,
            panels=tuple(panels),
            dropped_count=dropped_count,
        )
        t0 = time.perf_counter()
        reranked = rerank_proposal(
            prop,
            threshold=meaning_threshold,
            results_dir=results_dir,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        _assert_no_i8_keys(reranked.to_dict(include_hidden=True))

        top_idx = reranked.visible[0].candidate.index if reranked.visible else 0
        shifted = bool(reranked.visible and top_idx != 0)
        evaluated_requests += 1
        if shifted:
            top_1_shifts += 1
        if len(candidates) >= 2:
            multi_candidate_requests += 1
            if shifted:
                multi_candidate_top_1_shifts += 1
        if cand_move_flags and cand_move_flags[0] is True:
            top_1_preserved_before_rerank += 1
        if 0 <= top_idx < len(cand_move_flags) and cand_move_flags[top_idx] is True:
            top_1_preserved_after_rerank += 1
        if reranked.gate_active:
            gate_active_requests += 1
        hidden_candidates_total += reranked.hidden_count
        rerank_overhead_ms.append(elapsed_ms)

        ablation_cases.append(
            {
                "case_id": case_id,
                "genre": genre,
                "move": move,
                "kept_candidates": len(candidates),
                "ordered_indices": [rc.candidate.index for rc in reranked.visible],
                "top_1_shifted": shifted,
                "candidate_move_preserved": cand_move_flags,
                "candidate_predicted_moves": cand_pred_moves,
                "candidate_move_confidences": cand_move_confs,
                "candidate_register_distance_after": cand_reg_dists,
                "rerank_overhead_ms": elapsed_ms,
            }
        )

    payload: dict[str, Any] = {
        "not_a_gate_verdict": True,
        "basis": (
            "LLM-built / public-OOD provisional offline critic-rerank ablation "
            "(expert_count=0; $0.00 USD; G-02/G-06 remain default-OFF)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "i6_default_enabled_signals": default_enabled_signals,
        "i6_default_gate_off_verified": i6_default_gate_off_verified,
        "i8_zero_aggregate_verified": True,
        "vf09_rerank": {
            "evaluated_requests": evaluated_requests,
            "top_1_shifts": top_1_shifts,
            "top_1_shift_rate": (
                round(top_1_shifts / evaluated_requests, 4)
                if evaluated_requests > 0
                else 0.0
            ),
            "multi_candidate_requests": multi_candidate_requests,
            "multi_candidate_top_1_shifts": multi_candidate_top_1_shifts,
            "multi_candidate_top_1_shift_rate": (
                round(multi_candidate_top_1_shifts / multi_candidate_requests, 4)
                if multi_candidate_requests > 0
                else 0.0
            ),
            "gate_active_requests": gate_active_requests,
            "hidden_candidates_total": hidden_candidates_total,
            "rerank_overhead_ms": _summarize_latency(rerank_overhead_ms),
            "ordering_kind": "default",
            "criteria": ["move_preserved", "register_fit"],
        },
        "vf01_move_preserved": {
            "evaluated_candidates": vf01_evaluated,
            "preserved_candidates": vf01_preserved,
            "preservation_rate": (
                round(vf01_preserved / vf01_evaluated, 4)
                if vf01_evaluated > 0
                else None
            ),
            "top_1_preserved_before_rerank": top_1_preserved_before_rerank,
            "top_1_preserved_rate_before_rerank": (
                round(top_1_preserved_before_rerank / evaluated_requests, 4)
                if evaluated_requests > 0
                else None
            ),
            "top_1_preserved_after_rerank": top_1_preserved_after_rerank,
            "top_1_preserved_rate_after_rerank": (
                round(top_1_preserved_after_rerank / evaluated_requests, 4)
                if evaluated_requests > 0
                else None
            ),
            "confidence": _summarize_numbers(vf01_confidences),
            "classifier_latency_ms": _summarize_latency(classifier_latency_ms),
            "predicted_move_counts": dict(sorted(vf01_predicted_moves.items())),
        },
        "vf04_register_fit": {
            "level": "block",
            "evaluated_candidates": vf04_evaluated,
            "improved_candidates": vf04_improved,
            "improvement_rate": (
                round(vf04_improved / vf04_evaluated, 4)
                if vf04_evaluated > 0
                else None
            ),
            "distance_before": _summarize_numbers(vf04_dist_before),
            "distance_after": _summarize_numbers(vf04_dist_after),
            "improvement": _summarize_numbers(vf04_improvements),
        },
        "cases": ablation_cases,
    }
    _assert_no_i8_keys(payload)
    return payload


def _eval_arm_vf01_only(
    case_items: Sequence[Mapping[str, Any]],
    *,
    move_predictor: Callable[[str, str], MovePrediction],
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Evaluate provisional VF-01 move preservation on one arm's kept candidates (counts-only)."""
    evaluated_requests = 0
    evaluated_candidates = 0
    preserved_candidates = 0
    top_1_preserved = 0
    confidences: list[float] = []
    latencies_ms: list[float] = []
    predicted_moves: Counter[str] = Counter()
    per_case: list[dict[str, Any]] = []

    for item in case_items:
        case_id = str(item["case_id"])
        move = str(item["move"])
        candidates = tuple(str(c) for c in item["candidates"])
        if not candidates:
            continue
        evaluated_requests += 1
        cand_flags: list[bool | None] = []
        cand_preds: list[str | None] = []
        cand_confs: list[float | None] = []
        for cand in candidates:
            t0 = time.perf_counter()
            entry = move_axis_entry(
                cand,
                intended_move=move,
                classifier_fn=lambda text, m=move: move_predictor(text, m),
                results_dir=results_dir,
                require_gate=False,
            )
            latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 4))
            if entry.status == "ok" and isinstance(entry.value, dict):
                evaluated_candidates += 1
                pres = bool(entry.value.get("preserved"))
                if pres:
                    preserved_candidates += 1
                cand_flags.append(pres)
                conf = entry.value.get("confidence")
                if isinstance(conf, (int, float)) and not isinstance(conf, bool):
                    confidences.append(float(conf))
                    cand_confs.append(round(float(conf), 6))
                else:
                    cand_confs.append(None)
                pred_m = entry.value.get("predicted_move")
                if isinstance(pred_m, str):
                    predicted_moves[pred_m] += 1
                    cand_preds.append(pred_m)
                else:
                    cand_preds.append(None)
            else:
                cand_flags.append(None)
                cand_preds.append(None)
                cand_confs.append(None)
        if cand_flags and cand_flags[0] is True:
            top_1_preserved += 1
        per_case.append(
            {
                "case_id": case_id,
                "move": move,
                "kept_candidates": len(candidates),
                "candidate_move_preserved": cand_flags,
                "candidate_predicted_moves": cand_preds,
                "candidate_move_confidences": cand_confs,
            }
        )

    return {
        "requests": evaluated_requests,
        "evaluated_candidates": evaluated_candidates,
        "preserved_candidates": preserved_candidates,
        "preservation_rate": (
            round(preserved_candidates / evaluated_candidates, 4)
            if evaluated_candidates > 0
            else None
        ),
        "top_1_preserved": top_1_preserved,
        "top_1_preserved_rate": (
            round(top_1_preserved / evaluated_requests, 4)
            if evaluated_requests > 0
            else None
        ),
        "confidence": _summarize_numbers(confidences),
        "classifier_latency_ms": _summarize_latency(latencies_ms),
        "predicted_move_counts": dict(sorted(predicted_moves.items())),
        "cases": per_case,
    }


def _compute_classifier_agreement(
    onnx_cases: Sequence[Mapping[str, Any]],
    mb_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact move & preservation agreement and confidence deltas between classifiers."""
    evaluated = 0
    exact_agree = 0
    pres_agree = 0
    both_pres = 0
    onnx_only = 0
    mb_only = 0
    neither = 0
    onnx_confs: list[float] = []
    mb_confs: list[float] = []
    conf_deltas: list[float] = []

    for o_case, m_case in zip(onnx_cases, mb_cases, strict=True):
        o_preds = o_case.get("candidate_predicted_moves") or []
        m_preds = m_case.get("candidate_predicted_moves") or []
        o_flags = o_case.get("candidate_move_preserved") or []
        m_flags = m_case.get("candidate_move_preserved") or []
        o_cs = o_case.get("candidate_move_confidences") or []
        m_cs = m_case.get("candidate_move_confidences") or []
        for op, mp, of, mf, oc, mc in zip(
            o_preds, m_preds, o_flags, m_flags, o_cs, m_cs, strict=True
        ):
            if op is None or mp is None or of is None or mf is None:
                continue
            evaluated += 1
            if op == mp:
                exact_agree += 1
            if bool(of) == bool(mf):
                pres_agree += 1
            if of and mf:
                both_pres += 1
            elif of and not mf:
                onnx_only += 1
            elif not of and mf:
                mb_only += 1
            else:
                neither += 1
            if isinstance(oc, (int, float)) and isinstance(mc, (int, float)):
                onnx_confs.append(float(oc))
                mb_confs.append(float(mc))
                conf_deltas.append(round(float(mc) - float(oc), 6))

    return {
        "evaluated_candidates": evaluated,
        "exact_move_agreements": exact_agree,
        "exact_move_agreement_rate": (
            round(exact_agree / evaluated, 4) if evaluated > 0 else None
        ),
        "preservation_agreements": pres_agree,
        "preservation_agreement_rate": (
            round(pres_agree / evaluated, 4) if evaluated > 0 else None
        ),
        "both_preserved": both_pres,
        "onnx_only_preserved": onnx_only,
        "modernbert_only_preserved": mb_only,
        "neither_preserved": neither,
        "onnx_confidence": _summarize_numbers(onnx_confs),
        "modernbert_confidence": _summarize_numbers(mb_confs),
        "confidence_delta_modernbert_minus_onnx": _summarize_numbers(conf_deltas),
    }


def _rate_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 4)


def run_paired_classifier_ablation(
    *,
    plain_case_items: Sequence[Mapping[str, Any]],
    exemplars_case_items: Sequence[Mapping[str, Any]],
    block_embed: Callable[[list[str]], list[LevelVector]],
    onnx_move_predictor: Callable[[str, str], MovePrediction],
    modernbert_move_predictor: Callable[[str, str], MovePrediction] | None = None,
    modernbert_scorer: Any | None = None,
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    register_profiles: Mapping[str, GenreRegisterProfile],
    meaning_threshold: float = 0.5,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Compare ONNX MLP vs ModernBertFastPathScorer on identical 3-arm candidate sets (I6/I8)."""
    flags = default_flags()
    default_enabled_signals = sum(1 for f in flags.values() if f.enabled)
    if default_enabled_signals != 0:
        raise ValueError(
            f"I6 violation: expected 0 default-enabled signals, got {default_enabled_signals}"
        )

    owns_mb_pred = modernbert_move_predictor is None
    if owns_mb_pred:
        mb_pred = _build_modernbert_sentence_move_predictor(
            hf_model_dir=hf_model_dir,
            device=device,
            scorer=modernbert_scorer,
        )
    else:
        mb_pred = modernbert_move_predictor

    try:
        onnx_plain = _eval_arm_vf01_only(
            plain_case_items, move_predictor=onnx_move_predictor, results_dir=results_dir
        )
        onnx_ex_critic = run_provisional_critic_ablation(
            case_items=exemplars_case_items,
            block_embed=block_embed,
            move_predictor=onnx_move_predictor,
            register_profiles=register_profiles,
            meaning_threshold=meaning_threshold,
            results_dir=results_dir,
        )

        mb_plain = _eval_arm_vf01_only(
            plain_case_items, move_predictor=mb_pred, results_dir=results_dir
        )
        mb_ex_critic = run_provisional_critic_ablation(
            case_items=exemplars_case_items,
            block_embed=block_embed,
            move_predictor=mb_pred,
            register_profiles=register_profiles,
            meaning_threshold=meaning_threshold,
            results_dir=results_dir,
        )

        mb_telemetry = mb_pred.telemetry() if hasattr(mb_pred, "telemetry") else {}
    finally:
        if owns_mb_pred and hasattr(mb_pred, "close"):
            mb_pred.close()

    def _build_vf01_by_arm(
        plain_res: Mapping[str, Any], critic_res: Mapping[str, Any]
    ) -> dict[str, Any]:
        vf01_ex = critic_res["vf01_move_preserved"]
        n_req = critic_res["vf09_rerank"]["evaluated_requests"]
        return {
            "plain": {
                "requests": plain_res["requests"],
                "evaluated_candidates": plain_res["evaluated_candidates"],
                "preserved_candidates": plain_res["preserved_candidates"],
                "preservation_rate": plain_res["preservation_rate"],
                "top_1_preserved": plain_res["top_1_preserved"],
                "top_1_preserved_rate": plain_res["top_1_preserved_rate"],
                "confidence": plain_res["confidence"],
                "classifier_latency_ms": plain_res["classifier_latency_ms"],
                "predicted_move_counts": plain_res["predicted_move_counts"],
            },
            "exemplars": {
                "requests": n_req,
                "evaluated_candidates": vf01_ex["evaluated_candidates"],
                "preserved_candidates": vf01_ex["preserved_candidates"],
                "preservation_rate": vf01_ex["preservation_rate"],
                "top_1_preserved": vf01_ex["top_1_preserved_before_rerank"],
                "top_1_preserved_rate": vf01_ex["top_1_preserved_rate_before_rerank"],
                "confidence": vf01_ex["confidence"],
                "classifier_latency_ms": vf01_ex["classifier_latency_ms"],
                "predicted_move_counts": vf01_ex["predicted_move_counts"],
            },
            "exemplars_critic": {
                "requests": n_req,
                "top_1_preserved": vf01_ex["top_1_preserved_after_rerank"],
                "top_1_preserved_rate": vf01_ex["top_1_preserved_rate_after_rerank"],
            },
        }

    onnx_by_arm = _build_vf01_by_arm(onnx_plain, onnx_ex_critic)
    mb_by_arm = _build_vf01_by_arm(mb_plain, mb_ex_critic)

    agree_plain = _compute_classifier_agreement(onnx_plain["cases"], mb_plain["cases"])
    agree_ex = _compute_classifier_agreement(onnx_ex_critic["cases"], mb_ex_critic["cases"])
    agree_all = _compute_classifier_agreement(
        list(onnx_plain["cases"]) + list(onnx_ex_critic["cases"]),
        list(mb_plain["cases"]) + list(mb_ex_critic["cases"]),
    )

    choice_agree = 0
    choice_total = 0
    for oc, mc in zip(onnx_ex_critic["cases"], mb_ex_critic["cases"], strict=True):
        oi = oc.get("ordered_indices") or []
        mi = mc.get("ordered_indices") or []
        if oi and mi:
            choice_total += 1
            if oi[0] == mi[0]:
                choice_agree += 1

    onnx_r = onnx_ex_critic["vf09_rerank"]
    mb_r = mb_ex_critic["vf09_rerank"]
    paired_deltas = {
        "vf01_plain_preservation_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_by_arm["plain"]["preservation_rate"],
            onnx_by_arm["plain"]["preservation_rate"],
        ),
        "vf01_plain_top_1_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_by_arm["plain"]["top_1_preserved_rate"],
            onnx_by_arm["plain"]["top_1_preserved_rate"],
        ),
        "vf01_exemplars_preservation_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_by_arm["exemplars"]["preservation_rate"],
            onnx_by_arm["exemplars"]["preservation_rate"],
        ),
        "vf01_exemplars_top_1_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_by_arm["exemplars"]["top_1_preserved_rate"],
            onnx_by_arm["exemplars"]["top_1_preserved_rate"],
        ),
        "vf01_exemplars_critic_top_1_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_by_arm["exemplars_critic"]["top_1_preserved_rate"],
            onnx_by_arm["exemplars_critic"]["top_1_preserved_rate"],
        ),
        "vf09_top_1_shift_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_r["top_1_shift_rate"],
            onnx_r["top_1_shift_rate"],
        ),
        "vf09_multi_candidate_top_1_shift_rate_delta_modernbert_minus_onnx": _rate_delta(
            mb_r["multi_candidate_top_1_shift_rate"],
            onnx_r["multi_candidate_top_1_shift_rate"],
        ),
        "vf09_top_1_choice_agreements": choice_agree,
        "vf09_top_1_choice_total": choice_total,
        "vf09_top_1_choice_agreement_rate": (
            round(choice_agree / choice_total, 4) if choice_total > 0 else None
        ),
    }

    payload: dict[str, Any] = {
        "not_a_gate_verdict": True,
        "basis": (
            "LLM-built / public-OOD provisional paired ONNX vs ModernBertFastPathScorer "
            "ablation (expert_count=0; $0.00 USD; G-02/G-06/G-08 remain default-OFF)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "i6_default_enabled_signals": default_enabled_signals,
        "i6_default_gate_off_verified": bool(
            onnx_ex_critic["i6_default_gate_off_verified"]
            and mb_ex_critic["i6_default_gate_off_verified"]
        ),
        "i8_zero_aggregate_verified": True,
        "modernbert_telemetry": mb_telemetry,
        "classifiers": {
            "onnx": {
                "vf01_by_arm": onnx_by_arm,
                "exemplars_critic": onnx_ex_critic,
            },
            "modernbert-hf": {
                "vf01_by_arm": mb_by_arm,
                "exemplars_critic": mb_ex_critic,
            },
        },
        "classifier_agreement": {
            "plain": agree_plain,
            "exemplars": agree_ex,
            "all_candidates": agree_all,
        },
        "paired_deltas": paired_deltas,
    }
    _assert_no_i8_keys(payload)
    return payload


def normalize_section_type(heading: str | None) -> str:
    """Deterministically normalize a section heading into a canonical section type."""
    if not isinstance(heading, str):
        return "body"
    cleaned = " ".join(heading.strip().lower().split())
    if not cleaned:
        return "body"
    stripped = _LEADING_NUM_RE.sub("", cleaned).strip()
    candidate = stripped or cleaned
    for canonical, keywords in _SECTION_RULES:
        for kw in keywords:
            if kw in candidate:
                return canonical
    return "body"


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_numbers(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    return {
        "min": round(ordered[0], 4),
        "median": round(_percentile(ordered, 50.0), 4),
        "p95": round(_percentile(ordered, 95.0), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "max": round(ordered[-1], 4),
    }


def _summarize_latency(values_ms: Sequence[float]) -> dict[str, float] | None:
    if not values_ms:
        return None
    ordered = sorted(float(v) for v in values_ms)
    return {
        "min_ms": round(ordered[0], 4),
        "median_ms": round(_percentile(ordered, 50.0), 4),
        "p95_ms": round(_percentile(ordered, 95.0), 4),
        "mean_ms": round(statistics.fmean(ordered), 4),
        "max_ms": round(ordered[-1], 4),
    }


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            if FORBIDDEN_I8_KEY_RE.search(key_str):
                raise ValueError(
                    f"I8 / VF-10 violation: forbidden aggregate key {prefix}{key_str!r}"
                )
            _assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _write_bytes_atomic(path: Path, data: bytes) -> str:
    validate_safe_out_dir(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digest


def _stream_paragraph_vectors(
    vectors_path: Path,
    needed_para_ids: set[str],
) -> tuple[dict[str, tuple[float, ...]], int]:
    """Stream sentence vectors.jsonl and average into L2-normalized paragraph vectors."""
    resolved = validate_public_input_path(vectors_path)
    try:
        import numpy as np
    except ImportError:
        np = None

    sums: dict[str, Any] = {}
    counts: dict[str, int] = {}
    dim: int | None = None

    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            node_id = rec.get("node_id")
            if not isinstance(node_id, str):
                continue
            para_id = node_id.rsplit("__s", 1)[0]
            if para_id not in needed_para_ids:
                continue
            raw_vec = rec.get("vector")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError(f"{resolved}: line {lineno}: empty or invalid vector")
            if dim is None:
                dim = len(raw_vec)
            elif len(raw_vec) != dim:
                raise ValueError(
                    f"{resolved}: line {lineno}: vector dim {len(raw_vec)} != {dim}"
                )
            if np is not None:
                arr = np.asarray(raw_vec, dtype=np.float64)
                if para_id in sums:
                    sums[para_id] += arr
                    counts[para_id] += 1
                else:
                    sums[para_id] = arr
                    counts[para_id] = 1
            else:
                vals = [float(x) for x in raw_vec]
                if para_id in sums:
                    acc = sums[para_id]
                    for j, v in enumerate(vals):
                        acc[j] += v
                    counts[para_id] += 1
                else:
                    sums[para_id] = vals
                    counts[para_id] = 1

    if dim is None or not sums:
        raise ValueError(f"{resolved}: no matching paragraph vectors loaded")

    result: dict[str, tuple[float, ...]] = {}
    for para_id, acc in sums.items():
        cnt = counts[para_id]
        if np is not None:
            mean_arr = acc / float(cnt)
            norm = float(np.linalg.norm(mean_arr))
            if norm > 0.0:
                result[para_id] = tuple((mean_arr / norm).tolist())
        else:
            mean_vals = [v / cnt for v in acc]
            norm = math.sqrt(math.fsum(v * v for v in mean_vals))
            if norm > 0.0:
                result[para_id] = tuple(v / norm for v in mean_vals)
    return result, dim


def _compute_doc_means(
    vectors_by_doc: Mapping[str, Sequence[tuple[float, ...]]],
    dim: int,
) -> dict[str, tuple[float, ...]]:
    try:
        import numpy as np
    except ImportError:
        np = None

    means: dict[str, tuple[float, ...]] = {}
    for doc_id, vecs in vectors_by_doc.items():
        if not vecs:
            continue
        if np is not None:
            arr = np.asarray(vecs, dtype=np.float64)
            means[doc_id] = tuple(arr.mean(axis=0).tolist())
        else:
            n = len(vecs)
            means[doc_id] = tuple(
                math.fsum(v[j] for v in vecs) / n for j in range(dim)
            )
    return means


def stratified_sample_cases(
    eligible_cases: Sequence[PilotPassageCase],
    *,
    count: int = 12,
    seed: int = 42,
) -> tuple[PilotPassageCase, ...]:
    """Deterministically sample ``count`` held-out cases stratified across move labels."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if not eligible_cases:
        raise ValueError("eligible_cases must be non-empty")

    rng = random.Random(seed)
    by_move: dict[str, list[PilotPassageCase]] = {}
    for case in sorted(eligible_cases, key=lambda c: c.case_id):
        by_move.setdefault(case.move, []).append(case)
    for move in sorted(by_move):
        rng.shuffle(by_move[move])

    moves_order = sorted(by_move.keys())
    selected: list[PilotPassageCase] = []
    selected_ids: set[str] = set()
    used_docs: set[str] = set()

    # Pass 1: round-robin across move labels preferring unseen documents.
    made_progress = True
    while len(selected) < count and made_progress:
        made_progress = False
        for move in moves_order:
            if len(selected) >= count:
                break
            bucket = by_move[move]
            pick_idx = None
            for idx, cand in enumerate(bucket):
                if cand.case_id not in selected_ids and cand.document_id not in used_docs:
                    pick_idx = idx
                    break
            if pick_idx is not None:
                chosen = bucket.pop(pick_idx)
                selected.append(chosen)
                selected_ids.add(chosen.case_id)
                used_docs.add(chosen.document_id)
                made_progress = True

    # Pass 2: round-robin across move labels allowing repeat documents if needed.
    made_progress = True
    while len(selected) < count and made_progress:
        made_progress = False
        for move in moves_order:
            if len(selected) >= count:
                break
            bucket = by_move[move]
            while bucket:
                chosen = bucket.pop(0)
                if chosen.case_id not in selected_ids:
                    selected.append(chosen)
                    selected_ids.add(chosen.case_id)
                    made_progress = True
                    break

    return tuple(selected)


def load_distill_3arm_dataset(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    count: int = 12,
    pca_dims: int = DEFAULT_PCA_DIMS,
    held_out_fraction: float = 0.2,
    split_seed: int = 0,
    sample_seed: int = 42,
    min_train_docs_per_bucket: int = 3,
    max_section_chars: int = 8000,
    min_passage_chars: int = 80,
    max_passage_chars: int = 900,
) -> ThreeArmDataset:
    """Build train-only 128-dim PCA ExemplarIndex + stratified held-out OOD-01 cases."""
    distill_root = Path(distill_dir)
    labels_path = validate_public_input_path(distill_root / "labels.jsonl")
    documents_path = validate_public_input_path(distill_root / "documents.jsonl")
    vectors_path = validate_public_input_path(distill_root / "vectors.jsonl")
    public_path = validate_public_input_path(public_jsonl)

    document_of = load_document_map(documents_path)
    raw_candidates = list(CandidateLabelStore(labels_path).iter_candidates())
    if not raw_candidates:
        raise ValueError(f"{labels_path}: no candidate labels found")

    adapted_candidates: list[dict[str, Any]] = []
    for cand in raw_candidates:
        src = str(cand.get("source", "")).strip().lower()
        if src in FORBIDDEN_SOURCE_VALUES or src not in ALLOWED_LABEL_SOURCES:
            raise ValueError(f"{labels_path}: forbidden label source {src!r}")
        adapted_candidates.append(
            {
                "node_id": cand["node_id"],
                "label": cand["label"],
                "source": "slow_layer" if src == "llm_consensus" else src,
                **({"model_version": cand["model_version"]} if "model_version" in cand else {}),
                **({"timestamp": cand["timestamp"]} if "timestamp" in cand else {}),
            }
        )

    split = build_training_set(
        adapted_candidates,
        document_of,
        held_out_fraction=held_out_fraction,
        seed=split_seed,
    )
    train_docs = frozenset(row[1] for row in split["train"])
    held_out_docs = frozenset(row[1] for row in split["held_out"])
    if train_docs & held_out_docs:
        raise ValueError("PT-01 split leak: train and held-out documents overlap")

    # Majority-vote paragraph move labels from sentence-level LLM-built labels.
    para_votes: dict[str, Counter[str]] = {}
    for node_id, _doc_id, move_label, _source in split["train"] + split["held_out"]:
        para_key = node_id.rsplit("__s", 1)[0]
        bucket = para_votes.get(para_key)
        if bucket is None:
            bucket = Counter()
            para_votes[para_key] = bucket
        bucket[move_label] += 1
    para_move = {
        pkey: sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for pkey, votes in para_votes.items()
    }

    # Stream public.jsonl to collect train paragraph metadata/text and held-out sections.
    train_meta: list[tuple[str, str, str, str, str, str]] = []
    held_raw_cases: list[tuple[str, str, str, str, str, Section, str]] = []
    needed_para_ids: set[str] = set()

    with public_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            use = str(row.get("use", "")).strip().lower()
            source = str(row.get("source", "")).strip().lower()
            if use in FORBIDDEN_USE_VALUES or source in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"Refused forbidden public.jsonl record use={use!r} source={source!r}"
                )
            doc_id = str(row["doc"])
            if doc_id not in train_docs and doc_id not in held_out_docs:
                continue
            sec_id = str(row["section"])
            heading = str(row.get("heading") or sec_id)
            section_type = normalize_section_type(heading)
            area = str(row.get("area") or "unknown")
            raw_paras = row.get("paragraphs") or []

            passages: list[Passage] = []
            for pi, p_obj in enumerate(raw_paras):
                text = str(p_obj.get("text", "")).strip()
                if not text:
                    continue
                pid = f"{doc_id}__{sec_id}__p{pi:04d}"
                move = para_move.get(pid)
                if not move:
                    continue
                passages.append(Passage(id=pid, text=text, move=move))
                if doc_id in train_docs and min_passage_chars <= len(text) <= max_passage_chars:
                    train_meta.append((pid, doc_id, source, section_type, move, text))
                    needed_para_ids.add(pid)

            if doc_id in held_out_docs and passages:
                section_text = "\n\n".join(p.text for p in passages)
                if len(section_text) <= max_section_chars:
                    section = Section(
                        id=f"{doc_id}__{sec_id}",
                        title=heading,
                        text=section_text,
                        passages=tuple(passages),
                    )
                    for p in passages:
                        if min_passage_chars <= len(p.text) <= max_passage_chars:
                            held_raw_cases.append(
                                (p.id, doc_id, source, section_type, p.move, section, area)
                            )
                            needed_para_ids.add(p.id)

    para_vectors, dim = _stream_paragraph_vectors(vectors_path, needed_para_ids)

    # Build train-only IndexedPassage records and fit 128-dim document-centered PCA.
    train_passages: list[IndexedPassage] = []
    train_bucket_docs: dict[tuple[str, str, str], set[str]] = {}
    for pid, doc_id, genre, sec_type, move, text in train_meta:
        vec = para_vectors.get(pid)
        if vec is None:
            continue
        train_passages.append(
            IndexedPassage(
                id=pid,
                document_id=doc_id,
                genre=genre,
                section_type=sec_type,
                move=move,
                level="block",
                text=text,
                vector=vec,
            )
        )
        train_bucket_docs.setdefault((genre, sec_type, move), set()).add(doc_id)

    if len(train_passages) < pca_dims:
        raise ValueError(
            f"Not enough train passages ({len(train_passages)}) for pca_dims={pca_dims}"
        )

    projection = fit_pca_projection(
        train_passages, n_components=pca_dims, center_by_document=True
    )
    pca_index = ExemplarIndex.from_passages(train_passages, projection=projection)
    train_register_profiles = _build_train_block_register_profiles(
        train_passages, min_support=min_train_docs_per_bucket
    )

    # Build held-out cases and per-document mean vectors.
    held_vectors_by_doc: dict[str, list[tuple[float, ...]]] = {}
    all_held_cases: list[PilotPassageCase] = []
    for pid, doc_id, genre, sec_type, move, section, area in held_raw_cases:
        vec = para_vectors.get(pid)
        if vec is None:
            continue
        held_vectors_by_doc.setdefault(doc_id, []).append(vec)
        all_held_cases.append(
            PilotPassageCase(
                case_id=pid,
                document_id=doc_id,
                genre=genre,
                section_type=sec_type,
                move=move,
                level="block",
                passage_id=pid,
                section=section,
                vector=vec,
                area=area,
            )
        )

    held_out_doc_means = _compute_doc_means(held_vectors_by_doc, dim)

    eligible = [
        c
        for c in all_held_cases
        if len(train_bucket_docs.get((c.genre, c.section_type, c.move), ()))
        >= min_train_docs_per_bucket
    ]
    if len(eligible) < count:
        eligible = [
            c
            for c in all_held_cases
            if len(train_bucket_docs.get((c.genre, c.section_type, c.move), ())) >= 1
        ]
    if not eligible:
        raise ValueError("No eligible held-out cases with matching train exemplar buckets")

    sampled = stratified_sample_cases(eligible, count=count, seed=sample_seed)
    digests = {
        "documents_jsonl": _sha256_file(documents_path),
        "labels_jsonl": _sha256_file(labels_path),
        "vectors_jsonl": _sha256_file(vectors_path),
        "public_jsonl": _sha256_file(public_path),
    }

    return ThreeArmDataset(
        train_docs=train_docs,
        held_out_docs=held_out_docs,
        pca_index=pca_index,
        pca_dims=pca_dims,
        train_passages_indexed=len(train_passages),
        held_out_doc_means=held_out_doc_means,
        all_held_out_cases=tuple(eligible),
        cases=sampled,
        input_digests=digests,
        train_register_profiles=train_register_profiles,
    )


def _deterministic_vec(tag: str, dim: int) -> tuple[float, ...]:
    rng = random.Random(tag)
    vals = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(math.fsum(v * v for v in vals)) or 1.0
    return tuple(v / norm for v in vals)


def build_synthetic_3arm_dataset(
    *,
    count: int = 6,
    pca_dims: int = 8,
    seed: int = 42,
) -> ThreeArmDataset:
    """Build deterministic offline synthetic train/held-out dataset with 0 doc overlap."""
    dim = max(16, pca_dims * 2)
    moves = (
        ("introduction", "provide_background_or_context"),
        ("methods", "describe_method_or_procedure"),
        ("results", "report_finding_or_observation"),
    )
    train_docs_list = [f"syn-train-doc-{i}" for i in range(1, 7)]
    held_docs_list = [f"syn-held-doc-{i}" for i in range(1, 7)]

    train_passages: list[IndexedPassage] = []
    for d_idx, doc_id in enumerate(train_docs_list):
        for m_idx, (sec_type, move) in enumerate(moves):
            pid = f"{doc_id}__sec-{m_idx}__p0000"
            text = (
                f"Training {sec_type} passage from {doc_id} for {move} "
                f"reporting 0.14 mV across {d_idx + 2} cycles (Table {m_idx + 1})."
            )
            train_passages.append(
                IndexedPassage(
                    id=pid,
                    document_id=doc_id,
                    genre="synthetic",
                    section_type=sec_type,
                    move=move,
                    level="block",
                    text=text,
                    vector=_deterministic_vec(f"train:{pid}", dim),
                )
            )

    projection = fit_pca_projection(
        train_passages, n_components=pca_dims, center_by_document=True
    )
    pca_index = ExemplarIndex.from_passages(train_passages, projection=projection)
    train_register_profiles = _build_train_block_register_profiles(
        train_passages, min_support=3
    )

    held_vectors_by_doc: dict[str, list[tuple[float, ...]]] = {}
    all_held: list[PilotPassageCase] = []
    for d_idx, doc_id in enumerate(held_docs_list):
        sec_type, move = moves[d_idx % len(moves)]
        pid = f"{doc_id}__sec-0__p0000"
        lead = Passage(
            id=f"{doc_id}__sec-0__p_lead",
            text=f"Context overview for {sec_type} measurements in {doc_id}.",
            move="provide_background_or_context",
        )
        target = Passage(
            id=pid,
            text=(
                f"Held-out {sec_type} passage from {doc_id} measuring 0.14 mV "
                f"drift across 4 cycles with 62% variance reduction (Table 1)."
            ),
            move=move,
        )
        section = Section(
            id=f"{doc_id}__sec-0",
            title=sec_type.title(),
            text=f"{lead.text}\n\n{target.text}",
            passages=(lead, target),
        )
        vec = _deterministic_vec(f"held:{pid}", dim)
        held_vectors_by_doc.setdefault(doc_id, []).append(vec)
        all_held.append(
            PilotPassageCase(
                case_id=pid,
                document_id=doc_id,
                genre="synthetic",
                section_type=sec_type,
                move=move,
                level="block",
                passage_id=pid,
                section=section,
                vector=vec,
                area="synthetic",
            )
        )

    held_means = _compute_doc_means(held_vectors_by_doc, dim)
    sampled = stratified_sample_cases(all_held, count=min(count, len(all_held)), seed=seed)
    return ThreeArmDataset(
        train_docs=frozenset(train_docs_list),
        held_out_docs=frozenset(held_docs_list),
        pca_index=pca_index,
        pca_dims=pca_dims,
        train_passages_indexed=len(train_passages),
        held_out_doc_means=held_means,
        all_held_out_cases=tuple(all_held),
        cases=sampled,
        input_digests={},
        train_register_profiles=train_register_profiles,
    )


def _verify_ge06_reproducible(rec: GenerationRunRecord) -> bool:
    rec_json = to_json(rec)
    round_tripped = from_json(rec_json)
    replay_map = {
        (rec.prompt, rec.exemplar_ids, rec.model, s): c
        for s, c in zip(rec.sampling, rec.candidates, strict=True)
    }
    return (
        rec.run_id == compute_run_id(rec)
        and round_tripped == rec
        and replay(rec, lambda p, exs, m, s: replay_map[(p, exs, m, s)])
    )


def _inspect_panels(
    panels: Sequence[VerificationPanel],
) -> tuple[int, int, list[int], list[int], list[float], bool]:
    support_checked = 0
    support_preserved = 0
    word_deltas: list[int] = []
    char_deltas: list[int] = []
    word_ratios: list[float] = []
    all_gated_not_available = True

    for panel in panels:
        pdict = panel.to_dict()
        _assert_no_i8_keys(pdict)
        if tuple(a["axis"] for a in pdict["axes"]) != AXIS_ORDER:
            raise ValueError("VerificationPanel axes deviated from AXIS_ORDER")
        for gated_axis in GATED_AXES:
            if panel.entry(gated_axis).status != "not_available":
                all_gated_not_available = False
        sup = panel.entry("Support preserved")
        if sup.status == "ok" and isinstance(sup.value, dict):
            support_checked += 1
            if sup.value.get("preserved") is True:
                support_preserved += 1
        ld = panel.entry("Length delta")
        if ld.status == "ok" and isinstance(ld.value, dict):
            if isinstance(ld.value.get("word_delta"), int):
                word_deltas.append(ld.value["word_delta"])
            if isinstance(ld.value.get("char_delta"), int):
                char_deltas.append(ld.value["char_delta"])
            if isinstance(ld.value.get("word_ratio"), (int, float)):
                word_ratios.append(float(ld.value["word_ratio"]))

    return (
        support_checked,
        support_preserved,
        word_deltas,
        char_deltas,
        word_ratios,
        all_gated_not_available,
    )


class _ArmAccumulator:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attempted = 0
        self.succeeded = 0
        self.failed = 0
        self.latencies_ms: list[float] = []
        self.same_doc_leaks = 0
        self.max_per_doc_violations = 0
        self.exemplars_retrieved = 0
        self.raw_total = 0
        self.dropped_total = 0
        self.kept_total = 0
        self.support_checked = 0
        self.support_preserved = 0
        self.word_deltas: list[int] = []
        self.char_deltas: list[int] = []
        self.word_ratios: list[float] = []
        self.all_reproducible = True
        self.all_gated_not_available = True
        self.rerank_evaluated = 0
        self.rerank_top1_shifts = 0
        self.rerank_gate_active = 0
        self.rerank_hidden_total = 0
        self.rerank_overhead_ms: list[float] = []

    def to_summary_dict(self, *, include_rerank: bool = False) -> dict[str, Any]:
        success_rate = (
            round(self.succeeded / self.attempted, 4) if self.attempted > 0 else 0.0
        )
        dedup_rate = (
            round(self.dropped_total / self.raw_total, 4) if self.raw_total > 0 else 0.0
        )
        support_rate = (
            round(self.support_preserved / self.support_checked, 4)
            if self.support_checked > 0
            else None
        )
        payload: dict[str, Any] = {
            "requests_attempted": self.attempted,
            "requests_succeeded": self.succeeded,
            "requests_failed": self.failed,
            "generation_success_rate": success_rate,
            "latency_ms": _summarize_latency(self.latencies_ms),
            "same_document_exemplar_leaks": self.same_doc_leaks,
            "max_per_document_violations": self.max_per_doc_violations,
            "exemplars_retrieved_total": self.exemplars_retrieved,
            "exemplars_retrieved_mean": (
                round(self.exemplars_retrieved / self.succeeded, 4)
                if self.succeeded > 0
                else 0.0
            ),
            "raw_candidates_total": self.raw_total,
            "dropped_near_duplicates_total": self.dropped_total,
            "kept_candidates_total": self.kept_total,
            "deduplication_rate": dedup_rate,
            "vf03_support_checked_total": self.support_checked,
            "vf03_support_preserved_total": self.support_preserved,
            "vf03_numeric_preservation_rate": support_rate,
            "vf06_length_delta": {
                "word_delta": _summarize_numbers(self.word_deltas),
                "char_delta": _summarize_numbers(self.char_deltas),
                "word_ratio": _summarize_numbers(self.word_ratios),
            },
            "ge06_reproducibility_verified": self.all_reproducible and self.failed == 0,
            "gated_axes_all_not_available": self.all_gated_not_available,
        }
        if include_rerank:
            payload["vf09_rerank"] = {
                "evaluated_requests": self.rerank_evaluated,
                "top_1_shifts": self.rerank_top1_shifts,
                "top_1_shift_rate": (
                    round(self.rerank_top1_shifts / self.rerank_evaluated, 4)
                    if self.rerank_evaluated > 0
                    else 0.0
                ),
                "gate_active_requests": self.rerank_gate_active,
                "hidden_candidates_total": self.rerank_hidden_total,
                "rerank_overhead_ms": _summarize_latency(self.rerank_overhead_ms),
                "ordering_kind": "default",
                "criteria": ["move_preserved", "register_fit"],
            }
        return payload


def run_g02_3arm_pilot(
    *,
    dataset: ThreeArmDataset,
    client: Any,
    base_sampling: SamplingParams,
    n_candidates: int = 2,
    exemplar_limit: int = 3,
    max_per_document: int = 1,
    cutoff: float = 0.95,
    meaning_threshold: float = 0.5,
    dedup_embedder: str = "hashed",
    embed: Callable[[list[str]], list[LevelVector]] | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    continue_on_error: bool = False,
    dry_run: bool = False,
    critic_panel_hook: Callable[[str, tuple[str, ...]], tuple[VerificationPanel, ...]]
    | None = None,
    provisional_critic_ablation: bool = False,
    ablation_block_embed: Callable[[list[str]], list[LevelVector]] | None = None,
    ablation_move_predictor: Callable[[str, str], MovePrediction] | None = None,
    ablation_register_profiles: Mapping[str, GenreRegisterProfile] | None = None,
    onnx_path: Path | None = None,
    fast_classifier: str = "onnx",
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    modernbert_scorer: Any | None = None,
    capture_candidates: bool = False,
) -> dict[str, Any]:
    """Execute Arm A (plain), Arm B (exemplars), and Arm C (exemplars_critic)."""
    if not dataset.cases:
        raise ValueError("dataset.cases must be non-empty")
    if dataset.train_docs & dataset.held_out_docs:
        raise ValueError("train_docs and held_out_docs must be disjoint")
    if dedup_embedder not in DEDUP_EMBEDDER_CHOICES:
        raise ValueError(
            f"Unsupported dedup_embedder {dedup_embedder!r}; "
            f"expected one of {DEDUP_EMBEDDER_CHOICES!r}"
        )
    if fast_classifier not in FAST_CLASSIFIER_CHOICES:
        raise ValueError(
            f"Unsupported fast_classifier {fast_classifier!r}; "
            f"expected one of {FAST_CLASSIFIER_CHOICES!r}"
        )
    if device not in DEVICE_CHOICES:
        raise ValueError(
            f"Unsupported device {device!r}; expected one of {DEVICE_CHOICES!r}"
        )

    # Verify I6 default-OFF signal gating (0 default signals enabled).
    flags = default_flags()
    default_enabled_signals = sum(1 for f in flags.values() if f.enabled)
    if default_enabled_signals != 0:
        raise ValueError(
            f"I6 violation: expected 0 default-enabled signals, got {default_enabled_signals}"
        )

    owned_embedders: list[BgeM3DenseEmbedder] = []
    if embed is not None:
        embed_fn = embed
    else:
        built = build_dedup_embedder(dedup_embedder, level=Level.BLOCK)
        if isinstance(built, BgeM3DenseEmbedder):
            owned_embedders.append(built)
        embed_fn = built

    arm_a = _ArmAccumulator("plain")
    arm_b = _ArmAccumulator("exemplars")
    arm_c = _ArmAccumulator("exemplars_critic")

    case_reports: list[dict[str, Any]] = []
    run_records_json: list[str] = []
    ablation_items: list[dict[str, Any]] = []
    captured_cases: list[dict[str, Any]] = []
    t_wall_start = time.perf_counter()

    try:
        for case in dataset.cases:
            if case.document_id in dataset.train_docs:
                raise ValueError(
                    f"Split leak: held-out case {case.case_id} belongs to train_docs"
                )
            context = build_context(case.section, case.passage_id, k=2, max_chars=16000)
            case_entry: dict[str, Any] = {
                "case_id": case.case_id,
                "document_id": case.document_id,
                "genre": case.genre,
                "section_type": case.section_type,
                "move": case.move,
                "area": case.area,
                "arms": {},
            }
            captured_entry: dict[str, Any] = {
                "case_id": case.case_id,
                "document_id": case.document_id,
                "genre": case.genre,
                "section_type": case.section_type,
                "move": case.move,
                "area": case.area,
                "original_text": context.passage.text,
            }

            # --- Arm A: plain (0 exemplars) ---
            arm_a.attempted += 1
            t0 = time.perf_counter()
            try:
                prop_a = propose(
                    context,
                    (),
                    client=client,
                    base_sampling=base_sampling,
                    n=n_candidates,
                    embed=embed_fn,
                    cutoff=cutoff,
                    current_document_id=case.document_id,
                    section_type=case.section_type,
                    exemplar_limit=0,
                )
                lat_a = round((time.perf_counter() - t0) * 1000.0, 4)
                if len(prop_a.record.exemplar_ids) != 0:
                    raise ValueError("Arm A (plain) must include 0 exemplars")
                repro_a = _verify_ge06_reproducible(prop_a.record)
                if not repro_a:
                    arm_a.all_reproducible = False
                run_records_json.append(to_json(prop_a.record))

                sup_chk, sup_ok, w_d, c_d, w_r, gated_na = _inspect_panels(prop_a.panels)
                arm_a.succeeded += 1
                arm_a.latencies_ms.append(lat_a)
                arm_a.raw_total += len(prop_a.record.candidates)
                arm_a.dropped_total += prop_a.dropped_count
                arm_a.kept_total += len(prop_a.candidates)
                arm_a.support_checked += sup_chk
                arm_a.support_preserved += sup_ok
                arm_a.word_deltas.extend(w_d)
                arm_a.char_deltas.extend(c_d)
                arm_a.word_ratios.extend(w_r)
                if not gated_na:
                    arm_a.all_gated_not_available = False

                case_entry["arms"]["plain"] = {
                    "status": "ok",
                    "run_id": prop_a.record.run_id,
                    "reproducible": repro_a,
                    "exemplar_count": 0,
                    "same_document_leaks": 0,
                    "raw_candidates": len(prop_a.record.candidates),
                    "dropped_near_duplicates": prop_a.dropped_count,
                    "kept_candidates": len(prop_a.candidates),
                    "vf03_support_preserved": sup_ok,
                    "vf03_support_checked": sup_chk,
                    "vf06_word_deltas": w_d,
                    "latency_ms": lat_a,
                }
                if capture_candidates:
                    captured_entry["plain_raw_candidates"] = list(prop_a.record.candidates)
                    captured_entry["plain_record_json"] = to_json(prop_a.record)
            except Exception as exc:
                lat_a = round((time.perf_counter() - t0) * 1000.0, 4)
                arm_a.failed += 1
                case_entry["arms"]["plain"] = {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "latency_ms": lat_a,
                }
                if not continue_on_error:
                    raise

            # --- Arm B: exemplars (128-dim PCA EX-02/EX-03 retrieval, limit=3, max_per_doc=1) ---
            arm_b.attempted += 1
            arm_c.attempted += 1
            prop_b: Proposal | None = None
            lat_b = 0.0
            leaks_b = 0
            prompt_leaks = 0
            mpd_viol = 0
            t0 = time.perf_counter()
            try:
                retrieved = dataset.pca_index.retrieve(
                    genre=case.genre,
                    section_type=case.section_type,
                    move=case.move,
                    query_vector=case.vector,
                    query_level=case.level,
                    current_document_id=case.document_id,
                    limit=exemplar_limit,
                    max_per_document=max_per_document,
                    query_document_mean=dataset.held_out_doc_means.get(case.document_id),
                )
                leaks_b = sum(
                    1 for r in retrieved if r.passage.document_id == case.document_id
                )
                doc_counts = Counter(r.passage.document_id for r in retrieved)
                mpd_viol = sum(1 for c in doc_counts.values() if c > max_per_document)
                if leaks_b != 0:
                    raise ValueError(
                        f"EX-02 same-document exemplar leak detected for {case.case_id}"
                    )
                if mpd_viol != 0:
                    raise ValueError(
                        f"EX-03 max_per_document={max_per_document} violation for {case.case_id}"
                    )

                retrieved_exemplars = tuple(r.to_exemplar() for r in retrieved)
                ex_doc_map = {ex.id: ex.document_id for ex in retrieved_exemplars}

                prop_b = propose(
                    context,
                    retrieved_exemplars,
                    client=client,
                    base_sampling=base_sampling,
                    n=n_candidates,
                    embed=embed_fn,
                    cutoff=cutoff,
                    current_document_id=case.document_id,
                    section_type=case.section_type,
                    exemplar_limit=exemplar_limit,
                )
                lat_b = round((time.perf_counter() - t0) * 1000.0, 4)

                prompt_leaks = sum(
                    1
                    for ex_id in prop_b.record.exemplar_ids
                    if ex_doc_map.get(ex_id) == case.document_id
                )
                if prompt_leaks != 0:
                    raise ValueError(f"GE-02 prompt leak detected for {case.case_id}")

                repro_b = _verify_ge06_reproducible(prop_b.record)
                if not repro_b:
                    arm_b.all_reproducible = False
                run_records_json.append(to_json(prop_b.record))

                sup_chk_b, sup_ok_b, w_d_b, c_d_b, w_r_b, gated_na_b = _inspect_panels(
                    prop_b.panels
                )
                arm_b.succeeded += 1
                arm_b.latencies_ms.append(lat_b)
                arm_b.same_doc_leaks += leaks_b + prompt_leaks
                arm_b.max_per_doc_violations += mpd_viol
                arm_b.exemplars_retrieved += len(prop_b.record.exemplar_ids)
                arm_b.raw_total += len(prop_b.record.candidates)
                arm_b.dropped_total += prop_b.dropped_count
                arm_b.kept_total += len(prop_b.candidates)
                arm_b.support_checked += sup_chk_b
                arm_b.support_preserved += sup_ok_b
                arm_b.word_deltas.extend(w_d_b)
                arm_b.char_deltas.extend(c_d_b)
                arm_b.word_ratios.extend(w_r_b)
                if not gated_na_b:
                    arm_b.all_gated_not_available = False

                case_entry["arms"]["exemplars"] = {
                    "status": "ok",
                    "run_id": prop_b.record.run_id,
                    "reproducible": repro_b,
                    "exemplar_ids": list(prop_b.record.exemplar_ids),
                    "exemplar_count": len(prop_b.record.exemplar_ids),
                    "same_document_leaks": leaks_b + prompt_leaks,
                    "raw_candidates": len(prop_b.record.candidates),
                    "dropped_near_duplicates": prop_b.dropped_count,
                    "kept_candidates": len(prop_b.candidates),
                    "vf03_support_preserved": sup_ok_b,
                    "vf03_support_checked": sup_chk_b,
                    "vf06_word_deltas": w_d_b,
                    "latency_ms": lat_b,
                }
                if capture_candidates:
                    captured_entry["exemplars_raw_candidates"] = list(
                        prop_b.record.candidates
                    )
                    captured_entry["exemplars_record_json"] = to_json(prop_b.record)
                if provisional_critic_ablation:
                    ablation_items.append(
                        {
                            "case_id": case.case_id,
                            "genre": case.genre,
                            "move": case.move,
                            "original_text": context.passage.text,
                            "candidates": prop_b.candidates,
                            "record": prop_b.record,
                            "dropped_count": prop_b.dropped_count,
                        }
                    )
            except Exception as exc:
                lat_b = round((time.perf_counter() - t0) * 1000.0, 4)
                arm_b.failed += 1
                arm_c.failed += 1
                err_entry = {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "latency_ms": lat_b,
                }
                case_entry["arms"]["exemplars"] = dict(err_entry)
                case_entry["arms"]["exemplars_critic"] = dict(err_entry)
                if not continue_on_error:
                    raise

            # --- Arm C: exemplars_critic (isolated try/except so Arm B stays untouched) ---
            if prop_b is not None:
                t_c0 = time.perf_counter()
                try:
                    if critic_panel_hook is not None:
                        c_panels = critic_panel_hook(
                            context.passage.text, prop_b.candidates
                        )
                        prop_c = Proposal(
                            record=prop_b.record,
                            candidates=prop_b.candidates,
                            panels=c_panels,
                            dropped_count=prop_b.dropped_count,
                        )
                    else:
                        prop_c = prop_b

                    reranked = rerank_proposal(
                        prop_c,
                        threshold=meaning_threshold,
                        results_dir=results_dir,
                    )
                    rerank_ms = round((time.perf_counter() - t_c0) * 1000.0, 4)
                    lat_c_total = round(lat_b + rerank_ms, 4)
                    _assert_no_i8_keys(reranked.to_dict(include_hidden=True))

                    ordered_panels = tuple(rc.candidate.panel for rc in reranked.visible)
                    sup_chk_c, sup_ok_c, w_d_c, c_d_c, w_r_c, gated_na_c = (
                        _inspect_panels(ordered_panels)
                    )
                    repro_c = _verify_ge06_reproducible(prop_c.record)
                    if not repro_c:
                        arm_c.all_reproducible = False

                    top1_shifted = bool(
                        reranked.visible and reranked.visible[0].candidate.index != 0
                    )
                    arm_c.succeeded += 1
                    arm_c.latencies_ms.append(lat_c_total)
                    arm_c.rerank_overhead_ms.append(rerank_ms)
                    arm_c.same_doc_leaks += leaks_b + prompt_leaks
                    arm_c.max_per_doc_violations += mpd_viol
                    arm_c.exemplars_retrieved += len(prop_c.record.exemplar_ids)
                    arm_c.raw_total += len(prop_c.record.candidates)
                    arm_c.dropped_total += prop_c.dropped_count
                    arm_c.kept_total += len(reranked.visible)
                    arm_c.support_checked += sup_chk_c
                    arm_c.support_preserved += sup_ok_c
                    arm_c.word_deltas.extend(w_d_c)
                    arm_c.char_deltas.extend(c_d_c)
                    arm_c.word_ratios.extend(w_r_c)
                    if not gated_na_c:
                        arm_c.all_gated_not_available = False
                    arm_c.rerank_evaluated += 1
                    if top1_shifted:
                        arm_c.rerank_top1_shifts += 1
                    if reranked.gate_active:
                        arm_c.rerank_gate_active += 1
                    arm_c.rerank_hidden_total += reranked.hidden_count

                    case_entry["arms"]["exemplars_critic"] = {
                        "status": "ok",
                        "run_id": prop_c.record.run_id,
                        "reproducible": repro_c,
                        "exemplar_count": len(prop_c.record.exemplar_ids),
                        "same_document_leaks": leaks_b + prompt_leaks,
                        "kept_candidates": len(reranked.visible),
                        "hidden_candidates": reranked.hidden_count,
                        "gate_active": reranked.gate_active,
                        "top_1_shifted": top1_shifted,
                        "ordered_indices": [rc.candidate.index for rc in reranked.visible],
                        "vf03_support_preserved": sup_ok_c,
                        "vf03_support_checked": sup_chk_c,
                        "vf06_word_deltas": w_d_c,
                        "rerank_overhead_ms": rerank_ms,
                        "latency_ms": lat_c_total,
                    }
                except Exception as exc:
                    rerank_ms = round((time.perf_counter() - t_c0) * 1000.0, 4)
                    arm_c.failed += 1
                    case_entry["arms"]["exemplars_critic"] = {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "latency_ms": round(lat_b + rerank_ms, 4),
                    }
                    if not continue_on_error:
                        raise

            case_reports.append(case_entry)
            if capture_candidates:
                captured_cases.append(captured_entry)

        ablation_result: dict[str, Any] | None = None
        if provisional_critic_ablation and ablation_items:
            reg_profiles = (
                ablation_register_profiles
                if ablation_register_profiles is not None
                else dataset.train_register_profiles
            )
            owned_ablation_bge: BgeM3DenseEmbedder | None = None

            def _get_ablation_bge() -> BgeM3DenseEmbedder:
                nonlocal owned_ablation_bge
                if owned_ablation_bge is None:
                    owned_ablation_bge = BgeM3DenseEmbedder(level=Level.BLOCK)
                    owned_embedders.append(owned_ablation_bge)
                return owned_ablation_bge

            if ablation_block_embed is not None:
                block_emb: Callable[[list[str]], list[LevelVector]] = ablation_block_embed
            elif isinstance(embed_fn, BgeM3DenseEmbedder):
                block_emb = embed_fn
            elif ablation_register_profiles is None:
                ablation_bge = _get_ablation_bge()
                block_emb = lambda texts, _b=ablation_bge: _b.embed_with_level(
                    texts, level=Level.BLOCK
                )
            else:
                block_emb = embed_fn

            owned_mb_pred: Any = None
            if ablation_move_predictor is not None:
                move_pred = ablation_move_predictor
            elif fast_classifier == "modernbert-hf":
                move_pred = _build_modernbert_sentence_move_predictor(
                    hf_model_dir=hf_model_dir,
                    device=device,
                    scorer=modernbert_scorer,
                )
                owned_mb_pred = move_pred
            else:
                resolved_onnx = (
                    onnx_path
                    if onnx_path is not None
                    else DEFAULT_DISTILL_DIR / DEFAULT_ONNX_NAME
                )
                if isinstance(block_emb, BgeM3DenseEmbedder):
                    bge_for_sent = block_emb
                elif isinstance(embed_fn, BgeM3DenseEmbedder):
                    bge_for_sent = embed_fn
                else:
                    bge_for_sent = _get_ablation_bge()
                sent_emb: Callable[[Sequence[str]], list[LevelVector]] = (
                    lambda texts, _b=bge_for_sent: _b.embed_with_level(
                        texts, level=Level.SENTENCE
                    )
                )
                move_pred = _build_onnx_sentence_move_predictor(
                    resolved_onnx, sentence_embed=sent_emb
                )
            try:
                ablation_result = run_provisional_critic_ablation(
                    case_items=ablation_items,
                    block_embed=block_emb,
                    move_predictor=move_pred,
                    register_profiles=reg_profiles,
                    meaning_threshold=meaning_threshold,
                    results_dir=results_dir,
                )
            finally:
                if owned_mb_pred is not None and hasattr(owned_mb_pred, "close"):
                    owned_mb_pred.close()
    finally:
        for emb in owned_embedders:
            emb.close()

    total_wall_s = round(time.perf_counter() - t_wall_start, 4)
    arm_a_dict = arm_a.to_summary_dict(include_rerank=False)
    arm_b_dict = arm_b.to_summary_dict(include_rerank=False)
    arm_c_dict = arm_c.to_summary_dict(include_rerank=True)

    summary: dict[str, Any] = {
        "schema": "g02-live-3arm-steering-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD provisional (public open-license OOD-01 only; "
            "expert_count=0; $0.00 USD; not a G-02 gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "not_a_gate_verdict": True,
        "dry_run": dry_run,
        "offline_local_only": True,
        "unwired_by_design": True,
        "i6_default_enabled_signals": default_enabled_signals,
        "i8_zero_aggregate_verified": True,
        "model": client.model,
        "config": {
            "n_candidates": n_candidates,
            "exemplar_limit": exemplar_limit,
            "max_per_document": max_per_document,
            "cutoff": cutoff,
            "dedup_embedder": dedup_embedder,
            "fast_classifier": fast_classifier,
            "provisional_critic_ablation": provisional_critic_ablation,
            "meaning_threshold": meaning_threshold,
            "base_sampling": base_sampling.to_dict(),
        },
        "split": {
            "train_documents": len(dataset.train_docs),
            "held_out_documents": len(dataset.held_out_docs),
            "train_held_out_overlap": len(dataset.train_docs & dataset.held_out_docs),
            "train_passages_indexed": dataset.train_passages_indexed,
            "pca_dims": dataset.pca_dims,
            "pca_center_by_document": True,
            "eligible_held_out_passages": len(dataset.all_held_out_cases),
            "sampled_cases": len(dataset.cases),
            "sampled_distinct_documents": len({c.document_id for c in dataset.cases}),
            "sampled_move_counts": dict(sorted(Counter(c.move for c in dataset.cases).items())),
            "sampled_section_type_counts": dict(
                sorted(Counter(c.section_type for c in dataset.cases).items())
            ),
        },
        "input_digests": dict(dataset.input_digests),
        "arms": {
            "plain": arm_a_dict,
            "exemplars": arm_b_dict,
            "exemplars_critic": arm_c_dict,
        },
        "total_wall_s": total_wall_s,
        "cases": case_reports,
    }
    if ablation_result is not None:
        summary["provisional_critic_ablation"] = ablation_result
    _assert_no_i8_keys(summary)
    out: dict[str, Any] = {"summary": summary, "run_records": run_records_json}
    if capture_candidates:
        out["captured_candidates"] = {
            "schema": "g02-3arm-step-a-candidates/1",
            "computed_at": _utc_now_iso(),
            "model": client.model,
            "config": summary["config"],
            "split": summary["split"],
            "input_digests": summary["input_digests"],
            "cases": captured_cases,
        }
    return out


class _DryRunStubClient:
    """Offline deterministic client for ``--dry-run`` CLI verification."""

    def __init__(self, model: str = "dry-run-local-stub") -> None:
        self._model = model
        self._counter = 0

    @property
    def model(self) -> str:
        return self._model

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        self._counter += 1
        tag = "exemplar-steered" if '"document_id"' in prompt else "plain"
        return (
            f"Offline dry-run {tag} rewrite variant {self._counter} "
            f"(seed={sampling.seed}, temp={sampling.temperature:.2f}) preserving 0.14 mV and 4 cycles."
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m generation.live_g02_3arm_pilot",
        description="Live offline/local-only 3-arm G-02.3 steering pilot.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Execute the 3-arm G-02.3 steering pilot.")
    run_p.add_argument("--model", type=str, default="", help="Local llama-swap model id ($GQ_MODEL)")
    run_p.add_argument(
        "--base-url",
        type=str,
        default="",
        help="Local llama-swap base URL (defaults to LLAMA_SWAP_URL / LLAMASWAP_URL / local LAN gateway)",
    )
    run_p.add_argument(
        "--loopback-only",
        action="store_true",
        help="Enforce strict loopback-only URL guard (disallow RFC1918 LAN)",
    )
    run_p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Gitignored output directory")
    run_p.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    run_p.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    run_p.add_argument("--count", type=int, default=12, help="Number of stratified held-out passages")
    run_p.add_argument("--n-candidates", type=int, default=2, help="Candidates per arm request")
    run_p.add_argument("--exemplar-limit", type=int, default=3, help="EX-02 retrieval limit for Arm B/C")
    run_p.add_argument("--max-per-document", type=int, default=1, help="EX-03 max exemplars per doc")
    run_p.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS, help="PCA dimensions (default 128)")
    run_p.add_argument("--split-seed", type=int, default=0, help="PT-01 document split seed")
    run_p.add_argument("--sample-seed", type=int, default=42, help="Stratified held-out sampling seed")
    run_p.add_argument("--sampling-seed", type=int, default=42, help="Base LLM sampling seed")
    run_p.add_argument("--temperature", type=float, default=0.3, help="Base LLM sampling temperature")
    run_p.add_argument("--top-p", type=float, default=0.9, help="Base LLM sampling top_p")
    run_p.add_argument("--max-tokens", type=int, default=256, help="Base LLM sampling max_tokens")
    run_p.add_argument("--cutoff", type=float, default=0.95, help="Near-duplicate cosine cutoff")
    run_p.add_argument(
        "--dedup-embedder",
        choices=DEDUP_EMBEDDER_CHOICES,
        default="hashed",
        help="Candidate deduplication embedder ('hashed' default or opt-in GPU 'bge_m3')",
    )
    run_p.add_argument(
        "--provisional-critic-ablation",
        action="store_true",
        help="Opt-in offline VF-01/VF-04/VF-09 critic-rerank ablation (not a gate verdict; I6 default-OFF preserved)",
    )
    run_p.add_argument(
        "--onnx-path",
        type=Path,
        default=None,
        help="Path to CPU ONNX move classifier (default: <distill-dir>/r313-mlp-candidate.onnx)",
    )
    run_p.add_argument(
        "--fast-classifier",
        choices=FAST_CLASSIFIER_CHOICES,
        default="onnx",
        help="Provisional VF-01 move classifier ('onnx' default or opt-in 'modernbert-hf')",
    )
    run_p.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local HF release directory for ModernBertFastPathScorer",
    )
    run_p.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="cuda",
        help="Device for ModernBertFastPathScorer ('cuda' default or 'cpu')",
    )
    run_p.add_argument(
        "--save-candidates",
        type=Path,
        default=None,
        help="Optional gitignored output/ path to write 0o600 intermediate Step A candidates JSON",
    )
    run_p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP socket timeout (s)")
    run_p.add_argument("--synthetic", action="store_true", help="Use offline synthetic dataset")
    run_p.add_argument("--dry-run", action="store_true", help="Run with offline deterministic stub client")

    ablate_p = sub.add_parser(
        "ablate",
        help="Step B: offline GPU BGE-M3 dense dedup comparison + opt-in provisional critic ablation.",
    )
    ablate_p.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Step A 0o600 candidates JSON path under output/",
    )
    ablate_p.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    ablate_p.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    ablate_p.add_argument("--onnx-path", type=Path, default=None)
    ablate_p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ablate_p.add_argument("--cutoff", type=float, default=0.95)
    ablate_p.add_argument("--count", type=int, default=12)
    ablate_p.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    ablate_p.add_argument("--split-seed", type=int, default=0)
    ablate_p.add_argument("--sample-seed", type=int, default=42)
    ablate_p.add_argument(
        "--bge-precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="GPU precision for offline BAAI/bge-m3",
    )
    ablate_p.add_argument(
        "--provisional-critic-ablation",
        action="store_true",
        help="Opt-in offline VF-01/VF-04/VF-09 critic-rerank ablation (not a gate verdict)",
    )
    ablate_p.add_argument(
        "--fast-classifier",
        choices=FAST_CLASSIFIER_CHOICES,
        default="onnx",
        help="Provisional VF-01 move classifier ('onnx' default or opt-in 'modernbert-hf')",
    )
    ablate_p.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local HF release directory for ModernBertFastPathScorer",
    )
    ablate_p.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="cuda",
        help="Device for ModernBertFastPathScorer ('cuda' default or 'cpu')",
    )
    ablate_p.add_argument(
        "--paired-classifier-ablation",
        action="store_true",
        help="Run paired ONNX vs ModernBertFastPathScorer ablation on identical 3-arm candidates",
    )
    return parser


def _run_ablate_command(args: argparse.Namespace) -> int:
    t_wall_start = time.perf_counter()
    cand_path = validate_public_input_path(args.candidates)
    out_dir = validate_safe_out_dir(args.out)
    payload = json.loads(cand_path.read_text(encoding="utf-8"))
    cases = payload.get("cases") or []
    if not cases:
        raise ValueError(f"{cand_path}: no cases found")

    dataset = load_distill_3arm_dataset(
        distill_dir=args.distill_dir,
        public_jsonl=args.public_jsonl,
        count=args.count,
        pca_dims=args.pca_dims,
        split_seed=args.split_seed,
        sample_seed=args.sample_seed,
    )

    bge_embed = BgeM3DenseEmbedder(
        level=Level.BLOCK,
        precision=args.bge_precision,
    )

    if args.paired_classifier_ablation:
        block_cache: dict[str, LevelVector] = {}
        sent_cache: dict[str, LevelVector] = {}

        try:
            plain_batches = [
                c["plain_raw_candidates"]
                for c in cases
                if c.get("plain_raw_candidates")
            ]
            ex_batches = [
                c["exemplars_raw_candidates"]
                for c in cases
                if c.get("exemplars_raw_candidates")
            ]
            dedup_plain = compare_dedup_embedders(
                plain_batches, cutoff=args.cutoff, dense_embed=bge_embed
            )
            dedup_exemplars = compare_dedup_embedders(
                ex_batches, cutoff=args.cutoff, dense_embed=bge_embed
            )

            plain_items: list[dict[str, Any]] = []
            exemplars_items: list[dict[str, Any]] = []
            all_block_texts: list[str] = []
            all_sent_texts: list[str] = []

            for c in cases:
                orig = str(c["original_text"])
                all_block_texts.append(orig)
                p_raw = c.get("plain_raw_candidates") or []
                p_rec = c.get("plain_record_json")
                if p_raw and p_rec:
                    p_vecs = bge_embed(list(p_raw))
                    p_kept = remove_near_duplicates(list(p_raw), p_vecs, args.cutoff)
                    plain_items.append(
                        {
                            "case_id": c["case_id"],
                            "genre": c["genre"],
                            "move": c["move"],
                            "original_text": orig,
                            "candidates": tuple(p_kept),
                            "record": from_json(p_rec),
                            "dropped_count": len(p_raw) - len(p_kept),
                        }
                    )
                    for cand in p_kept:
                        all_block_texts.append(cand)
                        all_sent_texts.extend(
                            _segment_sentences_deterministic(cand) or [cand]
                        )

                e_raw = c.get("exemplars_raw_candidates") or []
                e_rec = c.get("exemplars_record_json")
                if e_raw and e_rec:
                    e_vecs = bge_embed(list(e_raw))
                    e_kept = remove_near_duplicates(list(e_raw), e_vecs, args.cutoff)
                    exemplars_items.append(
                        {
                            "case_id": c["case_id"],
                            "genre": c["genre"],
                            "move": c["move"],
                            "original_text": orig,
                            "candidates": tuple(e_kept),
                            "record": from_json(e_rec),
                            "dropped_count": len(e_raw) - len(e_kept),
                        }
                    )
                    for cand in e_kept:
                        all_block_texts.append(cand)
                        all_sent_texts.extend(
                            _segment_sentences_deterministic(cand) or [cand]
                        )

            unique_block = list(dict.fromkeys(all_block_texts))
            if unique_block:
                b_vecs = bge_embed.embed_with_level(unique_block, level=Level.BLOCK)
                for txt, vec in zip(unique_block, b_vecs, strict=True):
                    block_cache[txt] = vec

            unique_sent = list(dict.fromkeys(all_sent_texts))
            if unique_sent:
                s_vecs = bge_embed.embed_with_level(unique_sent, level=Level.SENTENCE)
                for txt, vec in zip(unique_sent, s_vecs, strict=True):
                    sent_cache[txt] = vec

            bge_telemetry = bge_embed.telemetry()
        finally:
            bge_embed.close()

        onnx_file = (
            args.onnx_path
            if args.onnx_path is not None
            else args.distill_dir / DEFAULT_ONNX_NAME
        )
        resolved_onnx = validate_public_input_path(onnx_file)
        onnx_sha = _sha256_file(resolved_onnx)
        resolved_hf = validate_public_dir_path(args.hf_model_dir)
        hf_config_path = resolved_hf / "config.json"
        hf_config_sha = _sha256_file(hf_config_path) if hf_config_path.is_file() else None

        onnx_pred = _build_onnx_sentence_move_predictor(
            resolved_onnx,
            sentence_embed=lambda texts: [sent_cache[t] for t in texts],
        )
        paired_result = run_paired_classifier_ablation(
            plain_case_items=plain_items,
            exemplars_case_items=exemplars_items,
            block_embed=lambda texts: [block_cache[t] for t in texts],
            onnx_move_predictor=onnx_pred,
            hf_model_dir=resolved_hf,
            device=args.device,
            register_profiles=dataset.train_register_profiles,
        )

        flags = default_flags()
        default_enabled_signals = sum(1 for f in flags.values() if f.enabled)
        summary: dict[str, Any] = {
            "schema": "g02-paired-modernbert-critic-ablation/1",
            "computed_at": _utc_now_iso(),
            "basis": (
                "LLM-built / public-OOD provisional paired ONNX vs ModernBertFastPathScorer "
                "ablation (public open-license OOD-01 only; expert_count=0; $0.00 USD; "
                "not a G-02/G-06/G-08 gate verdict)"
            ),
            "reference_provenance": "llm_built",
            "expert_count": 0,
            "cost_usd": 0.0,
            "not_a_gate_verdict": True,
            "offline_local_only": True,
            "unwired_by_design": True,
            "i6_default_enabled_signals": default_enabled_signals,
            "i8_zero_aggregate_verified": True,
            "source_model": payload.get("model"),
            "step_a_candidates_sha256": _sha256_file(cand_path),
            "onnx_sha256": onnx_sha,
            "hf_model_dir": str(resolved_hf),
            "hf_config_sha256": hf_config_sha,
            "device": args.device,
            "split": payload.get("split", {}),
            "input_digests": dict(dataset.input_digests),
            "bge_m3_telemetry": bge_telemetry,
            "dedup_comparison": {
                "plain": dedup_plain,
                "exemplars": dedup_exemplars,
            },
            "paired_classifier_ablation": paired_result,
            "total_wall_s": round(time.perf_counter() - t_wall_start, 4),
        }
        _assert_no_i8_keys(summary)

        summary_bytes = (
            json.dumps(
                summary,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        summary_path = out_dir / "paired_modernbert_ablation_summary.json"
        summary_sha = _write_bytes_atomic(summary_path, summary_bytes)
        print(
            json.dumps(
                {
                    "summary_path": str(summary_path),
                    "summary_sha256": summary_sha,
                    "i6_default_enabled_signals": default_enabled_signals,
                    "onnx_top_1_shift_rate": paired_result["classifiers"]["onnx"][
                        "exemplars_critic"
                    ]["vf09_rerank"]["top_1_shift_rate"],
                    "modernbert_top_1_shift_rate": paired_result["classifiers"][
                        "modernbert-hf"
                    ]["exemplars_critic"]["vf09_rerank"]["top_1_shift_rate"],
                    "agreement_all_exact_rate": paired_result["classifier_agreement"][
                        "all_candidates"
                    ]["exact_move_agreement_rate"],
                    "total_wall_s": summary["total_wall_s"],
                },
                sort_keys=True,
            )
        )
        return 0

    try:
        plain_batches = [
            c["plain_raw_candidates"]
            for c in cases
            if c.get("plain_raw_candidates")
        ]
        ex_batches = [
            c["exemplars_raw_candidates"]
            for c in cases
            if c.get("exemplars_raw_candidates")
        ]
        dedup_plain = compare_dedup_embedders(
            plain_batches, cutoff=args.cutoff, dense_embed=bge_embed
        )
        dedup_exemplars = compare_dedup_embedders(
            ex_batches, cutoff=args.cutoff, dense_embed=bge_embed
        )

        ablation_result: dict[str, Any] | None = None
        onnx_sha: str | None = None
        mb_telemetry: dict[str, Any] | None = None
        owned_mb_pred: Any = None
        if args.provisional_critic_ablation:
            if args.fast_classifier == "modernbert-hf":
                move_pred = _build_modernbert_sentence_move_predictor(
                    hf_model_dir=args.hf_model_dir,
                    device=args.device,
                )
                owned_mb_pred = move_pred
            else:
                onnx_file = (
                    args.onnx_path
                    if args.onnx_path is not None
                    else args.distill_dir / DEFAULT_ONNX_NAME
                )
                resolved_onnx = validate_public_input_path(onnx_file)
                onnx_sha = _sha256_file(resolved_onnx)
                move_pred = _build_onnx_sentence_move_predictor(
                    resolved_onnx,
                    sentence_embed=lambda texts: bge_embed.embed_with_level(
                        texts, level=Level.SENTENCE
                    ),
                )
            ablation_items: list[dict[str, Any]] = []
            for c in cases:
                raw_cands = c.get("exemplars_raw_candidates")
                rec_json = c.get("exemplars_record_json")
                if not raw_cands or not rec_json:
                    continue
                vecs = bge_embed(list(raw_cands))
                kept = remove_near_duplicates(list(raw_cands), vecs, args.cutoff)
                ablation_items.append(
                    {
                        "case_id": c["case_id"],
                        "genre": c["genre"],
                        "move": c["move"],
                        "original_text": c["original_text"],
                        "candidates": tuple(kept),
                        "record": from_json(rec_json),
                        "dropped_count": len(raw_cands) - len(kept),
                    }
                )
            try:
                ablation_result = run_provisional_critic_ablation(
                    case_items=ablation_items,
                    block_embed=bge_embed,
                    move_predictor=move_pred,
                    register_profiles=dataset.train_register_profiles,
                )
                if owned_mb_pred is not None and hasattr(owned_mb_pred, "telemetry"):
                    mb_telemetry = owned_mb_pred.telemetry()
            finally:
                if owned_mb_pred is not None and hasattr(owned_mb_pred, "close"):
                    owned_mb_pred.close()

        bge_telemetry = bge_embed.telemetry()
    finally:
        bge_embed.close()

    flags = default_flags()
    default_enabled_signals = sum(1 for f in flags.values() if f.enabled)
    summary: dict[str, Any] = {
        "schema": "g02-dense-dedup-critic-ablation/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD provisional (public open-license OOD-01 only; "
            "expert_count=0; $0.00 USD; not a G-02/G-06 gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "not_a_gate_verdict": True,
        "offline_local_only": True,
        "unwired_by_design": True,
        "i6_default_enabled_signals": default_enabled_signals,
        "i8_zero_aggregate_verified": True,
        "source_model": payload.get("model"),
        "step_a_candidates_sha256": _sha256_file(cand_path),
        "onnx_sha256": onnx_sha,
        "split": payload.get("split", {}),
        "input_digests": dict(dataset.input_digests),
        "bge_m3_telemetry": bge_telemetry,
        "dedup_comparison": {
            "plain": dedup_plain,
            "exemplars": dedup_exemplars,
        },
        "total_wall_s": round(time.perf_counter() - t_wall_start, 4),
    }
    if ablation_result is not None:
        summary["provisional_critic_ablation"] = ablation_result
    if mb_telemetry is not None:
        summary["modernbert_telemetry"] = mb_telemetry
    summary["fast_classifier"] = args.fast_classifier
    _assert_no_i8_keys(summary)

    summary_bytes = (
        json.dumps(
            summary,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    summary_path = out_dir / "dense_critic_summary.json"
    summary_sha = _write_bytes_atomic(summary_path, summary_bytes)
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "summary_sha256": summary_sha,
                "i6_default_enabled_signals": default_enabled_signals,
                "plain_hashed_dedup_rate": dedup_plain["hashed"]["deduplication_rate"],
                "plain_dense_dedup_rate": dedup_plain["dense"]["deduplication_rate"],
                "exemplars_hashed_dedup_rate": dedup_exemplars["hashed"]["deduplication_rate"],
                "exemplars_dense_dedup_rate": dedup_exemplars["dense"]["deduplication_rate"],
                "critic_top_1_shift_rate": (
                    ablation_result["vf09_rerank"]["top_1_shift_rate"]
                    if ablation_result is not None
                    else None
                ),
                "total_wall_s": summary["total_wall_s"],
            },
            sort_keys=True,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "ablate":
        return _run_ablate_command(args)

    out_dir = validate_safe_out_dir(args.out)
    if args.save_candidates is not None:
        validate_safe_out_dir(args.save_candidates.parent)
    if args.synthetic:
        dataset = build_synthetic_3arm_dataset(
            count=args.count, pca_dims=args.pca_dims, seed=args.sample_seed
        )
    else:
        dataset = load_distill_3arm_dataset(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            count=args.count,
            pca_dims=args.pca_dims,
            split_seed=args.split_seed,
            sample_seed=args.sample_seed,
        )

    if args.dry_run:
        client: Any = _DryRunStubClient(model=args.model or "dry-run-local-stub")
    else:
        if not args.model.strip():
            raise ValueError("--model is required for live runs (pass $GQ_MODEL or --dry-run)")
        base_url = (
            args.base_url.strip()
            or os.environ.get("LLAMA_SWAP_URL", "").strip()
            or os.environ.get("LLAMASWAP_URL", "").strip()
            or (DEFAULT_LOOPBACK_URL if args.loopback_only else DEFAULT_LAN_GATEWAY_URL)
        )
        client = LocalGatewayLLMClient(
            base_url,
            args.model.strip(),
            allow_lan=not args.loopback_only,
            timeout_s=args.timeout_s,
        )

    base_sampling = SamplingParams(
        seed=args.sampling_seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    result = run_g02_3arm_pilot(
        dataset=dataset,
        client=client,
        base_sampling=base_sampling,
        n_candidates=args.n_candidates,
        exemplar_limit=args.exemplar_limit,
        max_per_document=args.max_per_document,
        cutoff=args.cutoff,
        dedup_embedder=args.dedup_embedder,
        provisional_critic_ablation=args.provisional_critic_ablation,
        onnx_path=args.onnx_path,
        fast_classifier=args.fast_classifier,
        hf_model_dir=args.hf_model_dir,
        device=args.device,
        capture_candidates=args.save_candidates is not None,
        continue_on_error=True,
        dry_run=args.dry_run,
    )

    if args.save_candidates is not None and "captured_candidates" in result:
        cand_bytes = (
            json.dumps(
                result["captured_candidates"],
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        _write_bytes_atomic(args.save_candidates, cand_bytes)

    summary_bytes = (
        json.dumps(
            result["summary"],
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    summary_path = out_dir / "summary.json"
    summary_sha = _write_bytes_atomic(summary_path, summary_bytes)

    summary = result["summary"]
    arms = summary["arms"]
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "summary_sha256": summary_sha,
                "model": summary["model"],
                "sampled_cases": summary["split"]["sampled_cases"],
                "train_documents": summary["split"]["train_documents"],
                "held_out_documents": summary["split"]["held_out_documents"],
                "train_held_out_overlap": summary["split"]["train_held_out_overlap"],
                "i6_default_enabled_signals": summary["i6_default_enabled_signals"],
                "plain_succeeded": arms["plain"]["requests_succeeded"],
                "exemplars_succeeded": arms["exemplars"]["requests_succeeded"],
                "exemplars_critic_succeeded": arms["exemplars_critic"]["requests_succeeded"],
                "exemplars_same_doc_leaks": arms["exemplars"]["same_document_exemplar_leaks"],
                "total_wall_s": summary["total_wall_s"],
            },
            sort_keys=True,
        )
    )
    any_failed = any(
        arms[name]["requests_failed"] > 0
        for name in ("plain", "exemplars", "exemplars_critic")
    )
    return 0 if not any_failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
