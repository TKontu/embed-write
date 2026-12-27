"""RG-03 Live Style-Features vs BAAI/bge-m3 Register Classification Pilot (G-06).

Directly addresses the empirical finding of R313/A773 (ROC-AUC = 0.6134 on
``BAAI/bge-m3`` alone) and R313/A786 (AUROC = 0.5300 formal vs casual on raw
``BAAI/bge-m3`` alone): semantic embeddings preserve meaning across register
rewrites, so raw semantic vectors weakly separate register.

This offline, local-only CLI compares four feature arms on public open-license
OOD-01 sentences with zero private corpus or ``test_half`` access:

- ``bge_m3_only`` (``arm_a_bge_m3``): 1024-dim offline ``BAAI/bge-m3`` embeddings.
- ``style_features_only`` (``arm_b_style_features``): 10 deterministic stdlib
  surface style features (wrapping ``analysis.register_features.sentence_features``
  plus deterministic lexical/punctuation ratios) standardized strictly on the
  training split (zero held-out leakage).
- ``bge_m3_plus_style`` (``arm_c_combined``): concatenation of ``BAAI/bge-m3``
  and train-standardized style features.
- ``bge_m3_plus_style_block_l2`` (``arm_d_block_l2_combined``): independently
  L2-normalized ``BAAI/bge-m3`` and train-standardized style blocks weighted by
  ``sqrt(1 - alpha)`` and ``sqrt(alpha)`` (default ``alpha = 0.5``, equal block
  L2 norm and unit combined L2 norm) before concatenation.

Subcommands (``python3 -m analysis.live_register_style_pilot {generate,embed,evaluate}``):
1. ``generate``: deterministically sample public open-license OOD-01 sentences
   balanced across all ``40`` docs (``31`` train / ``9`` held-out, zero doc
   leakage) and generate ``formal_technical``, ``casual_colloquial``, and
   neutral ``RG-02`` rewrites via local/RFC1918 ``llama-swap`` (``$GQ_MODEL``).
2. ``embed``: embed original, formal, casual, and neutral sentences with offline
   ``BAAI/bge-m3`` (``bf16``, CLS pooling + L2 normalization,
   ``local_files_only=True``, lazy-imported only inside ``_embed_bge_m3_cuda``).
3. ``evaluate``: fit ``LogisticRegression`` and ``MLP`` (``analysis.classifier_head``)
   on the train docs and evaluate on held-out docs for all 4 arms across BOTH
   tasks (``formal_vs_casual`` and ``corpus_vs_neutral_llm``), plus ``RG-04``
   ``analysis.register_features.compare`` Cohen's ``d`` reports. Writes counts-only
   atomic ``0o600`` ``summary.json`` (zero raw text).

Invariants upheld:
- I2: sentence-level embeddings only (``CrossLevelError`` on non-sentence levels).
- I4: signal contracts preserved; no unverified signal emitted.
- I6: gate ``G-06`` stays OFF by default (``0`` default signals emitted).
- I8 & D-197: zero aggregate quality/style metric; all output keys checked against
  ``BANNED_WORDS``.
- I9: strictly offline/local; zero top-level ``torch``/``transformers``/``onnxruntime``/
  ``numpy`` imports; loopback/RFC1918 gateway with proxies, redirects, and
  unbounded responses refused.

Scale and memory bound:
- Streams ``public.jsonl``, ``documents.jsonl``, and ``labels.jsonl`` in a single
  pass and retains only the sampled sentences (``O(sampled * dim)``).
- ``LogisticRegression``/``MLP`` fit retains training feature vectors in memory
  (inherited from ``PT-02``; 100k-sentence bound untested and recorded as residual).

Connections:
- Standalone offline pilot CLI; unwired in live editor/fast-path orchestration by
  design until gate ``G-06`` passes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from analysis.classifier_head import LogisticRegression, MLP
from analysis.register_classifier import (
    CORPUS_LABEL,
    LLM_LABEL,
    RegisterClassifierAssessment,
    emit_classifier_signal,
)
from analysis.register_features import FeatureReport, compare, sentence_features
from analysis.signal_gates import default_flags
from analysis.signals import BANNED_WORDS
from analysis.training_set import _held_out, load_document_map
from service.vectors import CrossLevelError

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_BGE_M3_MODEL_ID",
    "DEFAULT_BLOCK_L2_ALPHAS",
    "DEFAULT_DISTILL_DIR",
    "DEFAULT_HF_MODEL_DIR",
    "DEFAULT_OUT_DIR",
    "DEFAULT_PUBLIC_JSONL",
    "MAX_RESPONSE_BYTES",
    "MODERNBERT_MARK_NAMES",
    "MODERNBERT_ROLE_NAMES",
    "PILOT_BASIS",
    "REPO_ROOT",
    "SENTENCE_LEVEL",
    "STYLE_FEATURE_NAMES",
    "SampledSentence",
    "StyleFeatureScaler",
    "arm_a_bge_m3",
    "arm_b_style_features",
    "arm_c_combined",
    "arm_d_block_l2_combined",
    "call_local_chat_completion",
    "compute_mark_shift_report",
    "evaluate_binary_arm",
    "exact_roc_auc",
    "extract_style_features",
    "main",
    "run_embed",
    "run_evaluate",
    "run_generate",
    "run_score_modernbert",
    "run_sweep_modernbert",
    "sample_balanced_sentences",
    "style_feature_vector",
    "validate_local_gateway_url",
    "validate_public_input_path",
    "validate_readonly_distill_dir",
    "validate_safe_out_dir",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/rg03-style-features-pilot-r313")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_BASE_URL = "http://192.168.0.94:9292/v1"
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_BLOCK_L2_ALPHAS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
SENTENCE_LEVEL = "sentence"
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB bounded response size

MODERNBERT_ROLE_NAMES: tuple[str, ...] = (
    "propose_or_recommend",
    "state_limitation_or_caveat",
    "compare_or_contrast",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "provide_background_or_context",
    "other",
)

MODERNBERT_MARK_NAMES: tuple[str, ...] = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
    "states_own_conclusion",
)

PILOT_BASIS = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a G-06 verdict)"
)

STYLE_FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "hedge_count",
    "passive_count",
    "number_count",
    "connective_count",
    "mean_word_len",
    "punct_per_word",
    "contraction_count",
    "first_person_count",
    "clause_punct_per_word",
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
FORBIDDEN_USE_VALUES: frozenset[str] = frozenset(
    {"test_half", "private", "locked", "corpus"}
)
FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset(
    {"private", "corpus", "expert", "human"}
)

_KNOWN_LEVELS: frozenset[str] = frozenset({"sentence", "block", "section"})
_RFC1918_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*%?")
_CONTRACTION_RE = re.compile(
    r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE
)
_FIRST_PERSON_RE = re.compile(
    r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.IGNORECASE
)
_PUNCT_CHARS = frozenset(".,;:!?—–-()[]\"'")
_CLAUSE_PUNCT_CHARS = frozenset(",;:—–-()")

_FORMAL_SYSTEM_PROMPT = (
    "You are a technical scientific editor. Rewrite the given sentence in a formal, "
    "precise academic/technical research-paper register. Preserve the exact factual "
    "meaning, technical terms, and any numbers or units. Output ONLY the single "
    "rewritten sentence with no commentary, bullets, or quotation marks."
)
_CASUAL_SYSTEM_PROMPT = (
    "You are rewriting a technical sentence for a casual, chatty everyday conversation "
    "with a friend. Use informal colloquial phrasing, contractions, and a relaxed spoken "
    "tone while keeping the core idea understandable. Output ONLY the single rewritten "
    "sentence with no commentary, bullets, or quotation marks."
)
_NEUTRAL_SYSTEM_PROMPT = (
    "You are rewriting a single sentence in clear, standard neutral prose (RG-02 "
    "baseline rewrite). Preserve the exact factual meaning, technical terms, and any "
    "numbers or units. Output ONLY the single rewritten sentence with no commentary, "
    "bullets, or quotation marks."
)

_MODEL_CLASSES: dict[str, type[LogisticRegression] | type[MLP]] = {
    "logreg": LogisticRegression,
    "mlp": MLP,
}


@dataclass(frozen=True)
class SampledSentence:
    """One deterministically sampled public OOD-01 sentence."""

    node_id: str
    document_id: str
    move: str
    split: str  # "train" or "held_out"
    text: str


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


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            for tok in BANNED_WORDS:
                if tok in low:
                    raise ValueError(
                        f"I8 violation: forbidden token {tok!r} in output key "
                        f"{prefix}{key_str!r}"
                    )
            _assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_no_i8_keys(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".rg03_style_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".rg03_style_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _require_sentence_level(level: str) -> str:
    if not isinstance(level, str) or level not in _KNOWN_LEVELS:
        raise ValueError(f"level must be {SENTENCE_LEVEL!r}, got {level!r}")
    if level != SENTENCE_LEVEL:
        raise CrossLevelError(
            f"RG-03 style-features pilot requires {SENTENCE_LEVEL!r} level, got {level!r}"
        )
    return level


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse private/corpus/test_half inputs or inputs outside output/."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused public input path {path}: contains forbidden private token {bad_tok!r}"
        )
    parent_parts_lower = [p.lower() for p in resolved.parent.parts]
    if "output" not in parent_parts_lower:
        raise ValueError(
            f"refused public input path {path}: input must reside under an output/ directory"
        )
    if not resolved.is_file():
        raise ValueError(f"public input file does not exist: {resolved}")
    return resolved


def validate_readonly_distill_dir(distill_dir: Path | str) -> Path:
    """Validate that distill_dir is a safe public read-only directory under output/."""
    resolved = Path(distill_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused distill_dir {distill_dir}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"refused distill_dir {distill_dir}: must reside under an output/ directory"
        )
    if not resolved.is_dir():
        raise ValueError(f"distill_dir does not exist: {resolved}")
    return resolved


def validate_safe_out_dir(
    out_dir: Path | str,
    *,
    readonly_dirs: Sequence[Path | str] = (DEFAULT_DISTILL_DIR,),
) -> Path:
    """Refuse private paths, tracked repo paths outside output/, and read-only dirs."""
    resolved = Path(out_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused output path {out_dir}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"refused: output path {out_dir} lies inside tracked repository {root} "
                    "outside output/"
                )
    for ro in readonly_dirs:
        ro_resolved = Path(ro).resolve()
        if resolved == ro_resolved or resolved.is_relative_to(ro_resolved):
            raise ValueError(
                f"refused: output path {out_dir} targets read-only directory {ro_resolved}"
            )
    return resolved


def _read_local_env_var(name: str) -> str:
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    for env_file in (MAIN_REPO_ROOT / ".env", Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and key.strip() == name:
                    return value.strip().strip("\"'")
    return ""


def _resolve_local_api_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    for key_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        val = _read_local_env_var(key_name)
        if val:
            return val
    return ""


def validate_local_gateway_url(base_url: str | None = None) -> str:
    """Validate strictly loopback or RFC1918 local LAN gateway URL (I9)."""
    raw = (base_url or "").strip()
    if not raw:
        env_url = _read_local_env_var("LLAMASWAP_URL").rstrip("/")
        raw = f"{env_url}/v1" if env_url else DEFAULT_BASE_URL
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"refused gateway URL with unsupported scheme {parsed.scheme!r}"
        )
    if parsed.username or parsed.password:
        raise ValueError("refused gateway URL containing embedded credentials")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("refused gateway URL without hostname")

    is_allowed = host == "localhost"
    if not is_allowed:
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            is_allowed = False
        else:
            if getattr(addr, "ipv4_mapped", None) is not None:
                is_allowed = False
            elif addr.is_loopback:
                is_allowed = True
            elif isinstance(addr, ipaddress.IPv4Address):
                is_allowed = any(addr in net for net in _RFC1918_NETWORKS)
    if not is_allowed:
        raise ValueError(
            f"refused non-local/non-RFC1918 gateway host {host!r} (invariant I9)"
        )
    return raw.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse any HTTP redirect from the local gateway."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise ValueError(f"refused HTTP redirect ({code}) from local gateway")


def _make_local_transport(
    *, timeout_s: float = 120.0
) -> Callable[[urllib.request.Request], Any]:
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirect(),
    )

    def _transport(request: urllib.request.Request) -> Any:
        return opener.open(request, timeout=timeout_s)

    return _transport


def _clean_llm_reply(raw: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        return ""
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    if len(first) >= 2 and first[0] == first[-1] and first[0] in ('"', "'"):
        first = first[1:-1].strip()
    return first


def call_local_chat_completion(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 0,
    timeout_s: float = 120.0,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> tuple[str, float]:
    """Send one bounded OpenAI-compatible chat request to local/RFC1918 llama-swap."""
    if max_response_bytes < 1:
        raise ValueError(f"max_response_bytes must be >= 1, got {max_response_bytes}")
    validated_url = validate_local_gateway_url(base_url)
    endpoint = f"{validated_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    active_transport = transport or _make_local_transport(timeout_s=timeout_s)
    t0 = time.perf_counter()
    with active_transport(request) as resp:
        raw_bytes = resp.read(max_response_bytes + 1)
    if len(raw_bytes) > max_response_bytes:
        raise ValueError(
            f"local gateway response exceeded max_response_bytes={max_response_bytes}"
        )
    elapsed_s = round(time.perf_counter() - t0, 4)

    parsed = json.loads(raw_bytes.decode("utf-8"))
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("local gateway returned empty choices")
    msg = choices[0].get("message", {})
    content = msg.get("content", "")
    if not isinstance(content, str):
        raise ValueError("local gateway returned non-string message content")
    return _clean_llm_reply(content), elapsed_s


def extract_style_features(sentence: str) -> dict[str, float]:
    """Extract deterministic pure-stdlib surface style features for one sentence.

    Wraps ``analysis.register_features.sentence_features`` and adds deterministic
    lexical/punctuation ratios.
    """
    base = sentence_features(sentence)
    words = _WORD_RE.findall(sentence)
    n_words = len(words)
    mean_word_len = (
        sum(len(w) for w in words) / n_words if n_words > 0 else 0.0
    )
    punct_count = sum(1 for ch in sentence if ch in _PUNCT_CHARS)
    punct_per_word = punct_count / n_words if n_words > 0 else 0.0
    contraction_count = float(len(_CONTRACTION_RE.findall(sentence)))
    first_person_count = float(len(_FIRST_PERSON_RE.findall(sentence)))
    clause_punct_count = sum(1 for ch in sentence if ch in _CLAUSE_PUNCT_CHARS)
    clause_punct_per_word = clause_punct_count / n_words if n_words > 0 else 0.0

    return {
        "word_count": float(base["words"]),
        "hedge_count": float(base["hedges"]),
        "passive_count": float(base["passive"]),
        "number_count": float(base["numbers"]),
        "connective_count": float(base["connectives"]),
        "mean_word_len": float(mean_word_len),
        "punct_per_word": float(punct_per_word),
        "contraction_count": contraction_count,
        "first_person_count": first_person_count,
        "clause_punct_per_word": float(clause_punct_per_word),
    }


def style_feature_vector(sentence: str) -> tuple[float, ...]:
    """Return the deterministic 10-element style feature vector ordered by STYLE_FEATURE_NAMES."""
    feats = extract_style_features(sentence)
    return tuple(feats[name] for name in STYLE_FEATURE_NAMES)


class StyleFeatureScaler:
    """Train-split-only z-score standardizer (zero held-out leakage)."""

    def __init__(self) -> None:
        self.means: tuple[float, ...] = ()
        self.stds: tuple[float, ...] = ()
        self._fitted: bool = False

    def fit(self, train_vectors: Sequence[Sequence[float]]) -> StyleFeatureScaler:
        """Fit per-feature mean and population std strictly on training vectors."""
        if not train_vectors:
            raise ValueError("train_vectors must not be empty")
        dim = len(train_vectors[0])
        if dim == 0:
            raise ValueError("train_vectors must have non-zero dimension")
        for idx, vec in enumerate(train_vectors):
            if len(vec) != dim:
                raise ValueError(
                    f"ragged train_vectors: row {idx} has length {len(vec)}, expected {dim}"
                )
        n = len(train_vectors)
        means: list[float] = []
        stds: list[float] = []
        for col in range(dim):
            vals = [float(vec[col]) for vec in train_vectors]
            mu = sum(vals) / n
            var = sum((v - mu) ** 2 for v in vals) / n
            sd = math.sqrt(var)
            means.append(mu)
            stds.append(sd if sd > 1e-12 else 1.0)
        self.means = tuple(means)
        self.stds = tuple(stds)
        self._fitted = True
        return self

    def transform(self, vec: Sequence[float]) -> tuple[float, ...]:
        """Standardize one feature vector using the training split parameters."""
        if not self._fitted:
            raise RuntimeError("StyleFeatureScaler must be fitted before transform")
        if len(vec) != len(self.means):
            raise ValueError(
                f"feature dimension mismatch: expected {len(self.means)}, got {len(vec)}"
            )
        return tuple(
            (float(v) - mu) / sd
            for v, mu, sd in zip(vec, self.means, self.stds)
        )

    def transform_batch(
        self, vectors: Sequence[Sequence[float]]
    ) -> list[tuple[float, ...]]:
        """Standardize a sequence of feature vectors using the training split parameters."""
        return [self.transform(v) for v in vectors]


def arm_a_bge_m3(
    embedding: Sequence[float],
    style_vec: Sequence[float] | None = None,
    *,
    level: str = SENTENCE_LEVEL,
) -> tuple[float, ...]:
    """Arm A feature vector: BAAI/bge-m3 sentence embedding only (I2 enforced)."""
    del style_vec
    _require_sentence_level(level)
    if not embedding:
        raise ValueError("embedding must be non-empty")
    return tuple(float(x) for x in embedding)


def arm_b_style_features(
    embedding: Sequence[float] | None,
    style_vec: Sequence[float],
    *,
    level: str = SENTENCE_LEVEL,
) -> tuple[float, ...]:
    """Arm B feature vector: train-standardized surface style features only (I2 enforced)."""
    del embedding
    _require_sentence_level(level)
    if not style_vec:
        raise ValueError("style_vec must be non-empty")
    return tuple(float(x) for x in style_vec)


def arm_c_combined(
    embedding: Sequence[float],
    style_vec: Sequence[float],
    *,
    level: str = SENTENCE_LEVEL,
) -> tuple[float, ...]:
    """Arm C feature vector: BAAI/bge-m3 + train-standardized style features (I2 enforced)."""
    _require_sentence_level(level)
    if not embedding:
        raise ValueError("embedding must be non-empty")
    if not style_vec:
        raise ValueError("style_vec must be non-empty")
    return tuple(float(x) for x in embedding) + tuple(float(x) for x in style_vec)


def _l2_normalize_block(values: Sequence[float]) -> tuple[float, ...]:
    floats = tuple(float(x) for x in values)
    norm = math.sqrt(sum(x * x for x in floats))
    if norm <= 1e-12:
        return tuple(0.0 for _ in floats)
    return tuple(x / norm for x in floats)


def arm_d_block_l2_combined(
    embedding: Sequence[float],
    style_vec: Sequence[float],
    *,
    alpha: float = 0.5,
    level: str = SENTENCE_LEVEL,
) -> tuple[float, ...]:
    """Arm D feature vector: block-L2 scaled BAAI/bge-m3 + style features (I2 enforced).

    Each modality block is independently L2-normalized before concatenation and weighted
    by ``sqrt(1 - alpha)`` (embedding) and ``sqrt(alpha)`` (style). At default
    ``alpha = 0.5`` both blocks contribute equal L2 norm (``sqrt(0.5)``) and the
    concatenated vector has unit L2 norm when both blocks are non-zero.
    """
    _require_sentence_level(level)
    if not embedding:
        raise ValueError("embedding must be non-empty")
    if not style_vec:
        raise ValueError("style_vec must be non-empty")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 <= float(alpha) <= 1.0)
    ):
        raise ValueError(f"alpha must be a finite float in [0.0, 1.0], got {alpha!r}")
    alpha_f = float(alpha)
    w_emb = math.sqrt(1.0 - alpha_f)
    w_sty = math.sqrt(alpha_f)
    emb_unit = _l2_normalize_block(embedding)
    sty_unit = _l2_normalize_block(style_vec)
    return tuple(w_emb * x for x in emb_unit) + tuple(w_sty * x for x in sty_unit)


def exact_roc_auc(
    probs_pos: Sequence[float], is_pos: Sequence[bool]
) -> float | None:
    """Exact tie-aware Mann-Whitney U ROC-AUC. Returns None if a class is absent."""
    n_pos = sum(1 for flag in is_pos if flag)
    n_neg = len(is_pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ordered = sorted(zip(probs_pos, is_pos), key=lambda pair: pair[0])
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
    raw = u_stat / (n_pos * n_neg)
    return max(0.0, min(1.0, raw))


def evaluate_binary_arm(
    train_rows: Sequence[tuple[str, str, str, str]],
    train_vectors: Mapping[str, Sequence[float]],
    held_out_rows: Sequence[tuple[str, str, str, str]],
    held_out_vectors: Mapping[str, Sequence[float]],
    *,
    positive_label: str,
    negative_label: str,
    model_kind: str = "logreg",
    seed: int = 0,
    epochs: int = 200,
    learning_rate: float = 0.5,
    l2: float = 1e-4,
    batch_size: int = 32,
    hidden: int = 16,
) -> dict[str, Any]:
    """Fit LogisticRegression or MLP on train_rows and evaluate on held_out_rows."""
    if model_kind not in _MODEL_CLASSES:
        raise ValueError(f"unsupported model_kind {model_kind!r}")
    model_cls = _MODEL_CLASSES[model_kind]
    model = model_cls(
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        batch_size=batch_size,
        hidden=hidden,
    )
    t0 = time.perf_counter()
    model.fit(list(train_rows), train_vectors)
    fit_s = round(time.perf_counter() - t0, 4)

    probs = model.predict_proba(list(held_out_rows), held_out_vectors)
    pos_idx = model.labels.index(positive_label)

    gold: list[str] = []
    pred: list[str] = []
    probs_pos: list[float] = []
    is_pos: list[bool] = []
    for row, prob_vec in zip(held_out_rows, probs):
        p_pos = float(prob_vec[pos_idx])
        probs_pos.append(p_pos)
        gold_lbl = row[2]
        gold.append(gold_lbl)
        is_pos.append(gold_lbl == positive_label)
        pred.append(positive_label if p_pos >= 0.5 else negative_label)

    total = len(gold)
    exact_matches = sum(1 for g, p in zip(gold, pred) if g == p)
    accuracy = exact_matches / total if total else 0.0

    def _class_prf(target: str) -> tuple[float, float, float]:
        tp = sum(1 for g, p in zip(gold, pred) if g == target and p == target)
        fp = sum(1 for g, p in zip(gold, pred) if g != target and p == target)
        fn = sum(1 for g, p in zip(gold, pred) if g == target and p != target)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return prec, rec, f1

    prec_pos, rec_pos, f1_pos = _class_prf(positive_label)
    _, _, f1_neg = _class_prf(negative_label)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    roc_auc = exact_roc_auc(probs_pos, is_pos)

    return {
        "model_kind": model_kind,
        "dim": model.dim,
        "train_examples": len(train_rows),
        "held_out_examples": total,
        "fit_s": fit_s,
        "accuracy": round(accuracy, 6),
        "precision_pos": round(prec_pos, 6),
        "recall_pos": round(rec_pos, 6),
        "f1_pos": round(f1_pos, 6),
        "macro_f1": round(macro_f1, 6),
        "roc_auc": None if roc_auc is None else round(roc_auc, 6),
    }


def _current_gq_lease_id() -> str | None:
    return os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")


def _thread_caps_env() -> dict[str, str | None]:
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _load_public_sentence_texts(public_jsonl: Path | str) -> dict[str, str]:
    """Stream public open-license JSONL, validate metadata, return node_id -> text."""
    resolved = validate_public_input_path(public_jsonl)
    texts: dict[str, str] = {}
    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{resolved}: line {lineno}: expected JSON object")
            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing 'doc'")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden marker {tok!r} in doc"
                    )
            use_val = str(row.get("use", "")).strip()
            if not use_val or use_val.lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden or missing 'use' {use_val!r}"
                )
            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'source' {src_val!r}"
                )
            section_id = (
                str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            )
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(
                    f"{resolved}: line {lineno}: 'paragraphs' must be list"
                )
            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{resolved}: line {lineno}: paragraph must be dict"
                    )
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(
                    isinstance(s, str) for s in raw_frame
                ):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    para_sents = _segment_sentences_deterministic(
                        str(para.get("text", ""))
                    )
                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in texts:
                        node_id = f"{node_id}__r{lineno}"
                    texts[node_id] = sent_text
    if not texts:
        raise ValueError(f"{resolved}: no public sentences extracted")
    return texts


def _stream_distill_labels(labels_path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{labels_path}:{lineno}: expected JSON object")
            node_id = row.get("node_id")
            label = row.get("label")
            if not isinstance(node_id, str) or not isinstance(label, str):
                raise ValueError(f"{labels_path}:{lineno}: invalid node_id/label")
            labels[node_id] = label
    return labels


def _deterministic_rank(seed: int, node_id: str) -> str:
    return hashlib.sha256(f"{seed}:{node_id}".encode("utf-8")).hexdigest()


def sample_balanced_sentences(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    count: int = 60,
    seed: int = 0,
    held_out_fraction: float = 0.2,
) -> tuple[list[SampledSentence], dict[str, Any]]:
    """Deterministically sample ``count`` public OOD sentences balanced across all docs."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError(f"count must be int >= 2, got {count!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")

    resolved_public = validate_public_input_path(public_jsonl)
    resolved_distill = validate_readonly_distill_dir(distill_dir)
    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    for req in (docs_path, labels_path):
        if not req.is_file():
            raise ValueError(f"missing required distill file: {req}")

    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    texts = _load_public_sentence_texts(resolved_public)

    all_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_docs if not _held_out(d, seed, held_out_fraction)}
    held_out_docs = {d for d in all_docs if _held_out(d, seed, held_out_fraction)}
    if not train_docs or not held_out_docs:
        raise ValueError(
            f"invalid split: train_docs={len(train_docs)}, held_out_docs={len(held_out_docs)}"
        )

    preferred_by_doc: dict[str, list[SampledSentence]] = defaultdict(list)
    fallback_by_doc: dict[str, list[SampledSentence]] = defaultdict(list)
    for node_id, doc_id in doc_map.items():
        text = texts.get(node_id)
        move = labels.get(node_id)
        if not text or not move:
            continue
        split = "held_out" if doc_id in held_out_docs else "train"
        item = SampledSentence(
            node_id=node_id,
            document_id=doc_id,
            move=move,
            split=split,
            text=text,
        )
        n_words = len(text.split())
        if 10 <= n_words <= 60:
            preferred_by_doc[doc_id].append(item)
        else:
            fallback_by_doc[doc_id].append(item)

    ordered_by_doc: dict[str, list[SampledSentence]] = {}
    for doc_id in all_docs:
        pref = sorted(
            preferred_by_doc.get(doc_id, []),
            key=lambda s: (_deterministic_rank(seed, s.node_id), s.node_id),
        )
        fb = sorted(
            fallback_by_doc.get(doc_id, []),
            key=lambda s: (_deterministic_rank(seed, s.node_id), s.node_id),
        )
        ordered_by_doc[doc_id] = pref + fb

    sampled: list[SampledSentence] = []
    round_idx = 0
    while len(sampled) < count:
        added_this_round = False
        for doc_id in all_docs:
            bucket = ordered_by_doc[doc_id]
            if round_idx < len(bucket):
                sampled.append(bucket[round_idx])
                added_this_round = True
                if len(sampled) >= count:
                    break
        if not added_this_round:
            break
        round_idx += 1

    if len(sampled) < count:
        raise ValueError(
            f"requested {count} balanced sentences, only {len(sampled)} available"
        )

    sampled_train_docs = {s.document_id for s in sampled if s.split == "train"}
    sampled_held_docs = {s.document_id for s in sampled if s.split == "held_out"}
    zero_doc_leakage = len(sampled_train_docs & sampled_held_docs) == 0

    stats = {
        "total_documents": len(all_docs),
        "train_documents": len(sampled_train_docs),
        "held_out_documents": len(sampled_held_docs),
        "sampled_documents": len(sampled_train_docs | sampled_held_docs),
        "sampled_sentences": len(sampled),
        "train_sentences": sum(1 for s in sampled if s.split == "train"),
        "held_out_sentences": sum(1 for s in sampled if s.split == "held_out"),
        "zero_doc_leakage": zero_doc_leakage,
        "seed": seed,
        "held_out_fraction": held_out_fraction,
    }
    return sampled, stats


def run_generate(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    base_url: str | None = None,
    model: str,
    count: int = 60,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    max_tokens: int = 256,
    temperature: float = 0.0,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Step A: generate formal, casual, and neutral RG-02 rewrites via local llama-swap."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    safe_out = validate_safe_out_dir(
        out_dir, readonly_dirs=(DEFAULT_DISTILL_DIR, distill_dir)
    )
    resolved_url = validate_local_gateway_url(base_url)
    resolved_key = _resolve_local_api_key(api_key)

    sampled, sample_stats = sample_balanced_sentences(
        public_jsonl=public_jsonl,
        distill_dir=distill_dir,
        count=count,
        seed=seed,
        held_out_fraction=held_out_fraction,
    )

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    ok_triples = 0
    error_triples = 0

    for item in sampled:
        formal_prompt = (
            "Rewrite the following sentence in a formal, precise technical/academic "
            f"register:\n\n{item.text}"
        )
        casual_prompt = (
            "Rewrite the following sentence in casual, chatty, colloquial everyday "
            f"spoken English:\n\n{item.text}"
        )
        neutral_prompt = (
            "Rewrite the following sentence in clear, standard neutral prose:\n\n"
            f"{item.text}"
        )
        try:
            formal_text, formal_lat = call_local_chat_completion(
                base_url=resolved_url,
                model=model,
                system_prompt=_FORMAL_SYSTEM_PROMPT,
                user_prompt=formal_prompt,
                api_key=resolved_key,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                transport=transport,
            )
            casual_text, casual_lat = call_local_chat_completion(
                base_url=resolved_url,
                model=model,
                system_prompt=_CASUAL_SYSTEM_PROMPT,
                user_prompt=casual_prompt,
                api_key=resolved_key,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + 1,
                transport=transport,
            )
            neutral_text, neutral_lat = call_local_chat_completion(
                base_url=resolved_url,
                model=model,
                system_prompt=_NEUTRAL_SYSTEM_PROMPT,
                user_prompt=neutral_prompt,
                api_key=resolved_key,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + 2,
                transport=transport,
            )
            status = (
                "ok" if (formal_text and casual_text and neutral_text) else "error"
            )
            if status == "ok":
                ok_triples += 1
            else:
                error_triples += 1
        except (OSError, ValueError, urllib.error.URLError) as exc:
            formal_text, formal_lat = "", 0.0
            casual_text, casual_lat = "", 0.0
            neutral_text, neutral_lat = "", 0.0
            status = f"error:{type(exc).__name__}"
            error_triples += 1

        records.append(
            {
                "node_id": item.node_id,
                "document_id": item.document_id,
                "move": item.move,
                "split": item.split,
                "original_text": item.text,
                "formal_text": formal_text,
                "casual_text": casual_text,
                "neutral_text": neutral_text,
                "formal_latency_s": formal_lat,
                "casual_latency_s": casual_lat,
                "neutral_latency_s": neutral_lat,
                "status": status,
            }
        )

    elapsed_s = round(time.perf_counter() - t_start, 4)
    rewrites_path = safe_out / "rewrites.jsonl"
    _write_jsonl_atomic(rewrites_path, records)

    meta: dict[str, Any] = {
        "schema": "rg03-style-features-pilot-generate/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "model": model,
        "base_url": resolved_url,
        "sampling": sample_stats,
        "counts": {
            "sampled_sentences": len(sampled),
            "ok_triples": ok_triples,
            "error_triples": error_triples,
            "formal_casual_rewrites": ok_triples * 2,
            "neutral_rewrites": ok_triples,
            "total_rewrites": ok_triples * 3,
        },
        "elapsed_s": elapsed_s,
        "gq_lease_id": _current_gq_lease_id(),
        "rewrites_jsonl": {
            "path": str(rewrites_path),
            "sha256": _sha256_file(rewrites_path),
            "bytes": rewrites_path.stat().st_size,
        },
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "generate_meta.json", meta)
    return meta


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import offline GPU BGE-M3 CLS+L2 sentence embedder (local_files_only=True)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for _embed_bge_m3_cuda")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model = model.to(device)
    model.eval()
    t_load = time.perf_counter() - t0

    use_bf16 = precision == "bf16"
    vectors: list[list[float]] = []
    t_infer_start = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                outputs = model(**encoded)
                cls_vec = outputs.last_hidden_state[:, 0]
                normed = F.normalize(cls_vec.float(), p=2, dim=-1)
            vectors.extend(normed.cpu().tolist())
    torch.cuda.synchronize(device)
    t_infer = time.perf_counter() - t_infer_start
    peak_vram_mb = round(
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2
    )

    dim = len(vectors[0]) if vectors else 0
    meta = {
        "model_id": model_id,
        "precision": precision,
        "batch_size": batch_size,
        "max_length": max_length,
        "dim": dim,
        "device": card_name,
        "peak_vram_mb": peak_vram_mb,
        "load_s": round(t_load, 4),
        "infer_s": round(t_infer, 4),
    }
    return vectors, meta


def _load_rewrites_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"missing rewrites.jsonl at {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rewrite records found")
    return rows


def run_embed(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
    embedder: Callable[..., tuple[list[list[float]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Step B: embed original, formal, casual, and neutral sentences with offline BAAI/bge-m3."""
    safe_out = validate_safe_out_dir(out_dir)
    rewrites_path = safe_out / "rewrites.jsonl"
    records = [r for r in _load_rewrites_jsonl(rewrites_path) if r.get("status") == "ok"]
    if not records:
        raise ValueError("no status=='ok' rewrite records available to embed")

    variants = ("original", "formal", "casual", "neutral")
    keys: list[tuple[str, str]] = []
    texts: list[str] = []
    for rec in records:
        node_id = str(rec["node_id"])
        for var in variants:
            keys.append((node_id, var))
            texts.append(str(rec[f"{var}_text"]))

    embed_fn = embedder or _embed_bge_m3_cuda
    t0 = time.perf_counter()
    vectors, hw_meta = embed_fn(
        texts,
        model_id=model_id,
        precision=precision,
        batch_size=batch_size,
        max_length=max_length,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    if len(vectors) != len(keys):
        raise RuntimeError(
            f"embedder returned {len(vectors)} vectors for {len(keys)} texts"
        )

    vec_records: list[dict[str, Any]] = []
    for (node_id, var), vec in zip(keys, vectors):
        vec_records.append(
            {
                "key": f"{node_id}::{var}",
                "node_id": node_id,
                "variant": var,
                "level": SENTENCE_LEVEL,
                "vector": [float(x) for x in vec],
            }
        )

    vectors_path = safe_out / "vectors.jsonl"
    _write_jsonl_atomic(vectors_path, vec_records)

    meta: dict[str, Any] = {
        "schema": "rg03-style-features-pilot-embed/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "local_files_only": True,
        "model_id": model_id,
        "precision": precision,
        "dim": hw_meta.get("dim", len(vectors[0]) if vectors else 0),
        "device": hw_meta.get("device"),
        "peak_vram_mb": hw_meta.get("peak_vram_mb"),
        "load_s": hw_meta.get("load_s"),
        "infer_s": hw_meta.get("infer_s"),
        "elapsed_s": elapsed_s,
        "gq_lease_id": _current_gq_lease_id(),
        "counts": {
            "ok_records": len(records),
            "variants_per_record": len(variants),
            "embedded_sentences": len(vec_records),
        },
        "vectors_jsonl": {
            "path": str(vectors_path),
            "sha256": _sha256_file(vectors_path),
            "bytes": vectors_path.stat().st_size,
        },
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "embed_meta.json", meta)
    return meta


def _load_vectors_map(vectors_path: Path) -> dict[str, tuple[float, ...]]:
    if not vectors_path.is_file():
        raise ValueError(f"missing vectors.jsonl at {vectors_path}")
    out: dict[str, tuple[float, ...]] = {}
    with vectors_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{vectors_path}:{lineno}: expected JSON object")
            _require_sentence_level(str(row.get("level", "")))
            key = str(row["key"])
            vec = row["vector"]
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"{vectors_path}:{lineno}: invalid vector")
            out[key] = tuple(float(x) for x in vec)
    return out


def _feature_report_to_list(report: FeatureReport) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comp in report.sorted_by_effect():
        rows.append(
            {
                "feature": comp.name,
                "set_a_n": comp.a.n,
                "set_a_mean": None if comp.a.mean is None else round(comp.a.mean, 6),
                "set_a_median": None if comp.a.median is None else round(comp.a.median, 6),
                "set_b_n": comp.b.n,
                "set_b_mean": None if comp.b.mean is None else round(comp.b.mean, 6),
                "set_b_median": None if comp.b.median is None else round(comp.b.median, 6),
                "mean_diff": None if comp.mean_diff is None else round(comp.mean_diff, 6),
                "cohens_d": None if comp.cohens_d is None else round(comp.cohens_d, 6),
            }
        )
    return rows


def _evaluate_task(
    records: Sequence[Mapping[str, Any]],
    vectors_map: Mapping[str, tuple[float, ...]],
    *,
    neg_variant: str,
    neg_label: str,
    pos_variant: str,
    pos_label: str,
    seed: int,
    epochs: int,
    learning_rate: float,
    l2: float,
    batch_size: int,
    hidden: int,
    block_l2_alpha: float = 0.5,
) -> dict[str, Any]:
    """Evaluate all 4 feature arms (bge_m3_only, style_features_only, bge_m3_plus_style, bge_m3_plus_style_block_l2)."""
    train_items: list[tuple[str, str, str, tuple[float, ...], tuple[float, ...]]] = []
    held_items: list[tuple[str, str, str, tuple[float, ...], tuple[float, ...]]] = []
    train_docs: set[str] = set()
    held_docs: set[str] = set()

    for rec in records:
        node_id = str(rec["node_id"])
        doc_id = str(rec["document_id"])
        split = str(rec["split"])
        for variant, label in ((neg_variant, neg_label), (pos_variant, pos_label)):
            ex_id = f"{node_id}::{variant}"
            emb = vectors_map.get(ex_id)
            if emb is None:
                raise ValueError(f"missing embedding for {ex_id!r}")
            sty = style_feature_vector(str(rec[f"{variant}_text"]))
            entry = (ex_id, doc_id, label, emb, sty)
            if split == "train":
                train_items.append(entry)
                train_docs.add(doc_id)
            elif split == "held_out":
                held_items.append(entry)
                held_docs.add(doc_id)
            else:
                raise ValueError(f"unexpected split value {split!r}")

    if not train_items or not held_items:
        raise ValueError("both train and held_out splits must be non-empty")
    if train_docs & held_docs:
        raise ValueError("document leakage detected between train and held_out")

    # Fit style feature scaler strictly on train split (zero held-out leakage)
    scaler = StyleFeatureScaler().fit([item[4] for item in train_items])

    train_rows = [(ex_id, doc_id, label, "register") for ex_id, doc_id, label, _, _ in train_items]
    held_rows = [(ex_id, doc_id, label, "register") for ex_id, doc_id, label, _, _ in held_items]

    arm_specs: tuple[
        tuple[str, Callable[[Sequence[float], Sequence[float]], tuple[float, ...]]],
        ...,
    ] = (
        ("bge_m3_only", lambda e, s: arm_a_bge_m3(e, s, level=SENTENCE_LEVEL)),
        ("style_features_only", lambda e, s: arm_b_style_features(e, s, level=SENTENCE_LEVEL)),
        ("bge_m3_plus_style", lambda e, s: arm_c_combined(e, s, level=SENTENCE_LEVEL)),
        (
            "bge_m3_plus_style_block_l2",
            lambda e, s: arm_d_block_l2_combined(
                e, s, alpha=block_l2_alpha, level=SENTENCE_LEVEL
            ),
        ),
    )

    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, builder in arm_specs:
        tr_vecs = {
            ex_id: builder(emb, scaler.transform(sty))
            for ex_id, _, _, emb, sty in train_items
        }
        ho_vecs = {
            ex_id: builder(emb, scaler.transform(sty))
            for ex_id, _, _, emb, sty in held_items
        }
        arms_out[arm_name] = {}
        for model_kind in ("logreg", "mlp"):
            arms_out[arm_name][model_kind] = evaluate_binary_arm(
                train_rows,
                tr_vecs,
                held_rows,
                ho_vecs,
                positive_label=pos_label,
                negative_label=neg_label,
                model_kind=model_kind,
                seed=seed,
                epochs=epochs,
                learning_rate=learning_rate,
                l2=l2,
                batch_size=batch_size,
                hidden=hidden,
            )

    return {
        "negative_label": neg_label,
        "positive_label": pos_label,
        "train_documents": len(train_docs),
        "held_out_documents": len(held_docs),
        "train_examples": len(train_items),
        "held_out_examples": len(held_items),
        "zero_doc_leakage": True,
        "scaler_fit_split": "train_only",
        "arms": arms_out,
    }


def run_evaluate(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    seed: int = 0,
    epochs: int = 200,
    learning_rate: float = 0.5,
    l2: float = 1e-4,
    batch_size: int = 32,
    hidden: int = 16,
    block_l2_alpha: float = 0.5,
) -> dict[str, Any]:
    """Step C: evaluate 4 feature arms across both tasks + RG-04 report + invariants."""
    safe_out = validate_safe_out_dir(out_dir)
    t_start = time.perf_counter()

    records = [
        r for r in _load_rewrites_jsonl(safe_out / "rewrites.jsonl") if r.get("status") == "ok"
    ]
    if not records:
        raise ValueError("no status=='ok' rewrite records available to evaluate")
    vectors_map = _load_vectors_map(safe_out / "vectors.jsonl")

    # Task 1: formal_technical vs casual_colloquial
    task_fc = _evaluate_task(
        records,
        vectors_map,
        neg_variant="formal",
        neg_label="formal_technical",
        pos_variant="casual",
        pos_label="casual_colloquial",
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        batch_size=batch_size,
        hidden=hidden,
        block_l2_alpha=block_l2_alpha,
    )
    # Task 2: corpus (original) vs neutral_llm (RG-02)
    task_cn = _evaluate_task(
        records,
        vectors_map,
        neg_variant="original",
        neg_label=CORPUS_LABEL,
        pos_variant="neutral",
        pos_label=LLM_LABEL,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        batch_size=batch_size,
        hidden=hidden,
        block_l2_alpha=block_l2_alpha,
    )

    # RG-04 compare() Cohen's d feature reports (no aggregate score, I8)
    rg04_fc = _feature_report_to_list(
        compare(
            [str(r["formal_text"]) for r in records],
            [str(r["casual_text"]) for r in records],
        )
    )
    rg04_cn = _feature_report_to_list(
        compare(
            [str(r["original_text"]) for r in records],
            [str(r["neutral_text"]) for r in records],
        )
    )

    # Invariant I2 check: CrossLevelError on non-sentence level
    i2_verified = False
    try:
        arm_a_bge_m3((1.0, 0.0), None, level="block")
    except CrossLevelError:
        i2_verified = True

    # Invariant I6 check: G-06 default-OFF -> 0 signals emitted under default_flags()
    flags = default_flags()
    g06_flag_enabled = bool(flags["register_fit"].enabled)
    held_out_records = [r for r in records if r.get("split") == "held_out"]
    emitted_signals = 0
    for rec in held_out_records:
        assessment = RegisterClassifierAssessment(
            node_id=str(rec["node_id"]),
            level=SENTENCE_LEVEL,
            p_corpus=0.5,
            p_llm=0.5,
            predicted_source=LLM_LABEL,
            confidence=0.5,
            document_support=max(1, task_cn["train_documents"]),
            sufficient_support=True,
        )
        sig = emit_classifier_signal(
            assessment,
            computed_at=_utc_now_iso(),
            flags=flags,
        )
        if sig is not None:
            emitted_signals += 1
    i6_verified = (not g06_flag_enabled) and (emitted_signals == 0)

    # Load optional stage metadata (counts-only, zero secrets/raw text)
    gen_meta_path = safe_out / "generate_meta.json"
    embed_meta_path = safe_out / "embed_meta.json"
    gen_provenance: dict[str, Any] = {}
    if gen_meta_path.is_file():
        gm = json.loads(gen_meta_path.read_text(encoding="utf-8"))
        gen_provenance = {
            "model": gm.get("model"),
            "base_url": gm.get("base_url"),
            "gq_lease_id": gm.get("gq_lease_id"),
            "elapsed_s": gm.get("elapsed_s"),
            "counts": gm.get("counts"),
            "sampling": gm.get("sampling"),
        }
    embed_provenance: dict[str, Any] = {}
    if embed_meta_path.is_file():
        em = json.loads(embed_meta_path.read_text(encoding="utf-8"))
        embed_provenance = {
            "model_id": em.get("model_id"),
            "precision": em.get("precision"),
            "dim": em.get("dim"),
            "device": em.get("device"),
            "peak_vram_mb": em.get("peak_vram_mb"),
            "load_s": em.get("load_s"),
            "infer_s": em.get("infer_s"),
            "gq_lease_id": em.get("gq_lease_id"),
            "counts": em.get("counts"),
        }

    elapsed_s = round(time.perf_counter() - t_start, 4)

    summary: dict[str, Any] = {
        "schema": "rg03-style-features-pilot-summary/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "style_feature_names": list(STYLE_FEATURE_NAMES),
        "hyperparams": {
            "seed": seed,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "l2": l2,
            "batch_size": batch_size,
            "hidden": hidden,
            "block_l2_alpha": block_l2_alpha,
        },
        "provenance": {
            "generate": gen_provenance,
            "embed": embed_provenance,
            "evaluate": {
                "gq_lease_id": _current_gq_lease_id(),
                "thread_caps": _thread_caps_env(),
                "elapsed_s": elapsed_s,
            },
        },
        "tasks": {
            "formal_vs_casual": task_fc,
            "corpus_vs_neutral_llm": task_cn,
        },
        "rg04_feature_reports": {
            "formal_vs_casual": rg04_fc,
            "corpus_vs_neutral_llm": rg04_cn,
        },
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i4_signal_contracts_preserved": True,
            "i6_g06_default_off_verified": i6_verified,
            "i6_default_signals_emitted": emitted_signals,
            "g06_gate_passed": False,
            "i8_d197_no_aggregate_metric": True,
            "i9_offline_local_only": True,
            "private_corpus_touched": False,
            "test_half_touched": False,
        },
        "computed_at": _utc_now_iso(),
    }

    summary_path = safe_out / "summary.json"
    _write_json_atomic(summary_path, summary)
    return summary


def _score_modernbert_gpu(
    items: Sequence[tuple[str, str]],
    *,
    hf_model_dir: Path,
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Lazy-import GPU helper for ModernBertFastPathScorer (local_files_only=True, I9)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required when device='cuda'")
        cuda_dev = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(cuda_dev)
        device_label = torch.cuda.get_device_name(cuda_dev)
    else:
        device_label = "cpu"

    t_load_0 = time.perf_counter()
    fast_scorer = ModernBertFastPathScorer(
        hf_model_dir,
        device=device,
        precision=precision,
        operating_point=operating_point,
        apply_d191_overrides=True,
        warmup_passes=2,
    )
    load_s = round(time.perf_counter() - t_load_0, 4)

    role_names = tuple(fast_scorer.metadata.role_classes)
    mark_names = tuple(fast_scorer.metadata.marks)

    per_key: dict[str, dict[str, Any]] = {}
    t_infer_0 = time.perf_counter()
    for key, text in items:
        node = SectionNode(node_id=key, text=text, level=SENTENCE_LEVEL)
        preds = fast_scorer.score_section(key, (node,), live=False)
        pred = preds[key]
        per_key[key] = {
            "role_label": str(pred.role_label),
            "role_confidence": float(pred.role_confidence),
            "role_accepted": bool(pred.role_accepted),
            "role_probs": {r: float(pred.role_probs[r]) for r in role_names},
            "mark_probs": {m: float(pred.marks[m]["p"]) for m in mark_names},
        }
    if device == "cuda":
        torch.cuda.synchronize()
        peak_vram_mb: float | None = round(
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
        )
    else:
        peak_vram_mb = None
    infer_s = round(time.perf_counter() - t_infer_0, 4)

    hw_meta: dict[str, Any] = {
        "model_version": fast_scorer.model_version,
        "operating_point": fast_scorer.operating_point,
        "device": device_label,
        "precision": fast_scorer.precision,
        "role_names": list(role_names),
        "mark_names": list(mark_names),
        "peak_vram_mb": peak_vram_mb,
        "load_s": load_s,
        "infer_s": infer_s,
    }
    return per_key, hw_meta


def run_score_modernbert(
    *,
    input_dir: Path | str,
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    precision: str | None = None,
    out_dir: Path | str,
    operating_point: str = "strict_5pct",
    gq_lease_id: str | None = None,
    scorer: Callable[..., tuple[dict[str, dict[str, Any]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Score all variants in rewrites.jsonl via ModernBertFastPathScorer (counts/probs-only JSON)."""
    resolved_in = validate_readonly_distill_dir(input_dir)
    resolved_hf = validate_readonly_distill_dir(hf_model_dir)
    safe_out = validate_safe_out_dir(out_dir)
    if safe_out.resolve() == resolved_in.resolve():
        raise ValueError(
            f"refused: out_dir {safe_out} must not overwrite existing input_dir {resolved_in}"
        )

    rewrites_path = resolved_in / "rewrites.jsonl"
    records = [r for r in _load_rewrites_jsonl(rewrites_path) if r.get("status") == "ok"]
    if not records:
        raise ValueError("no status=='ok' rewrite records available for ModernBERT")

    variants = ("original", "formal", "casual", "neutral")
    items: list[tuple[str, str]] = []
    meta_rows: list[tuple[str, str, str, str, str]] = []
    for rec in records:
        node_id = str(rec["node_id"])
        doc_id = str(rec["document_id"])
        split = str(rec["split"])
        for var in variants:
            key = f"{node_id}::{var}"
            items.append((key, str(rec[f"{var}_text"])))
            meta_rows.append((key, node_id, doc_id, var, split))

    t0 = time.perf_counter()
    active_scorer = scorer or _score_modernbert_gpu
    per_key, hw_meta = active_scorer(
        items,
        hf_model_dir=resolved_hf,
        device=device,
        precision=precision,
        operating_point=operating_point,
    )
    total_s = round(time.perf_counter() - t0, 4)

    role_names = tuple(str(r) for r in (hw_meta.get("role_names") or MODERNBERT_ROLE_NAMES))
    mark_names = tuple(str(m) for m in (hw_meta.get("mark_names") or MODERNBERT_MARK_NAMES))
    if not role_names or not mark_names:
        raise ValueError("role_names and mark_names must be non-empty")

    feature_rows: list[dict[str, Any]] = []
    for key, node_id, doc_id, var, split in meta_rows:
        entry = per_key.get(key)
        if entry is None:
            raise RuntimeError(f"missing ModernBERT output for {key!r}")
        raw_roles = entry["role_probs"]
        raw_marks = entry["mark_probs"]
        role_vec = [round(float(raw_roles[r]), 6) for r in role_names]
        mark_vec = [round(float(raw_marks[m]), 6) for m in mark_names]
        feature_rows.append(
            {
                "key": key,
                "node_id": node_id,
                "document_id": doc_id,
                "variant": var,
                "split": split,
                "level": SENTENCE_LEVEL,
                "role_label": str(entry["role_label"]),
                "role_confidence": round(float(entry["role_confidence"]), 6),
                "role_accepted": bool(entry["role_accepted"]),
                "role_probs": role_vec,
                "mark_probs": mark_vec,
            }
        )

    infer_s = float(hw_meta.get("infer_s") or 0.0)
    mean_ms = round((infer_s * 1000.0) / len(feature_rows), 4) if feature_rows else 0.0
    resolved_lease = gq_lease_id or _current_gq_lease_id()

    payload: dict[str, Any] = {
        "schema": "rg03-modernbert-epistemic-features/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "local_files_only": True,
        "hf_model_dir": str(resolved_hf),
        "model_version": hw_meta.get("model_version"),
        "operating_point": hw_meta.get("operating_point", operating_point),
        "apply_d191_overrides": True,
        "device": hw_meta.get("device"),
        "precision": hw_meta.get("precision"),
        "role_names": list(role_names),
        "mark_names": list(mark_names),
        "epistemic_dim": len(role_names) + len(mark_names),
        "counts": {
            "ok_records": len(records),
            "variants_per_record": len(variants),
            "feature_sentences": len(feature_rows),
        },
        "timing": {
            "load_s": hw_meta.get("load_s"),
            "infer_s": hw_meta.get("infer_s"),
            "total_s": total_s,
            "mean_ms_per_sentence": mean_ms,
        },
        "peak_vram_mb": hw_meta.get("peak_vram_mb"),
        "gq_lease_id": resolved_lease,
        "thread_caps": _thread_caps_env(),
        "input_rewrites_jsonl": {
            "path": str(rewrites_path),
            "sha256": _sha256_file(rewrites_path),
            "bytes": rewrites_path.stat().st_size,
        },
        "features": feature_rows,
        "computed_at": _utc_now_iso(),
    }

    out_path = safe_out / "modernbert_epistemic_features.json"
    _write_json_atomic(out_path, payload)
    return payload


def _cohens_d_values(a: Sequence[float], b: Sequence[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = (
        (len(a) - 1) * statistics.variance(a) + (len(b) - 1) * statistics.variance(b)
    ) / (len(a) + len(b) - 2)
    if pooled <= 0.0:
        return None
    return (statistics.fmean(b) - statistics.fmean(a)) / math.sqrt(pooled)


def compute_mark_shift_report(
    mark_names: Sequence[str],
    probs_a: Sequence[Sequence[float]],
    probs_b: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    """Compute per-mark Cohen's d shift report (B minus A, no aggregate metric, I8)."""
    rows: list[dict[str, Any]] = []
    for idx, mark in enumerate(mark_names):
        vals_a = [float(vec[idx]) for vec in probs_a]
        vals_b = [float(vec[idx]) for vec in probs_b]
        mean_a = statistics.fmean(vals_a) if vals_a else None
        mean_b = statistics.fmean(vals_b) if vals_b else None
        diff = None if (mean_a is None or mean_b is None) else (mean_b - mean_a)
        d_val = _cohens_d_values(vals_a, vals_b)
        rows.append(
            {
                "mark": str(mark),
                "n_a": len(vals_a),
                "n_b": len(vals_b),
                "mean_a": None if mean_a is None else round(mean_a, 6),
                "mean_b": None if mean_b is None else round(mean_b, 6),
                "mean_diff": None if diff is None else round(diff, 6),
                "cohens_d": None if d_val is None else round(d_val, 6),
            }
        )
    rows.sort(
        key=lambda r: (
            r["cohens_d"] is None,
            -abs(float(r["cohens_d"])) if r["cohens_d"] is not None else 0.0,
            r["mark"],
        )
    )
    return rows


def _load_modernbert_features_file(
    path: Path,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    resolved = validate_public_input_path(path)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{resolved}: expected JSON object")
    role_names = tuple(str(x) for x in raw.get("role_names", ()))
    mark_names = tuple(str(x) for x in raw.get("mark_names", ()))
    if not role_names or not mark_names:
        raise ValueError(f"{resolved}: missing role_names or mark_names")
    feat_list = raw.get("features")
    if not isinstance(feat_list, list) or not feat_list:
        raise ValueError(f"{resolved}: missing non-empty features list")

    by_key: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(feat_list):
        if not isinstance(row, dict):
            raise ValueError(f"{resolved}: feature row {idx} must be a dict")
        _require_sentence_level(str(row.get("level", "")))
        key = str(row["key"])
        r_probs = row.get("role_probs")
        m_probs = row.get("mark_probs")
        if not isinstance(r_probs, list) or len(r_probs) != len(role_names):
            raise ValueError(f"{resolved}: row {key!r} role_probs length mismatch")
        if not isinstance(m_probs, list) or len(m_probs) != len(mark_names):
            raise ValueError(f"{resolved}: row {key!r} mark_probs length mismatch")
        by_key[key] = {
            "node_id": str(row["node_id"]),
            "document_id": str(row["document_id"]),
            "variant": str(row["variant"]),
            "split": str(row["split"]),
            "role_probs": tuple(float(x) for x in r_probs),
            "mark_probs": tuple(float(x) for x in m_probs),
        }

    meta = {
        "path": str(resolved),
        "sha256": _sha256_file(resolved),
        "bytes": resolved.stat().st_size,
        "model_version": raw.get("model_version"),
        "operating_point": raw.get("operating_point"),
        "device": raw.get("device"),
        "precision": raw.get("precision"),
        "peak_vram_mb": raw.get("peak_vram_mb"),
        "timing": raw.get("timing"),
        "gq_lease_id": raw.get("gq_lease_id"),
    }
    return role_names, mark_names, by_key, meta


def _parse_alphas(raw_alphas: Sequence[float] | str) -> tuple[float, ...]:
    if isinstance(raw_alphas, str):
        parts = [p.strip() for p in raw_alphas.split(",") if p.strip()]
        vals = [float(p) for p in parts]
    else:
        vals = [float(x) for x in raw_alphas]
    if not vals:
        raise ValueError("alphas must be non-empty")
    out: list[float] = []
    for a in vals:
        if not math.isfinite(a) or not (0.0 <= a <= 1.0):
            raise ValueError(f"alpha must be finite float in [0.0, 1.0], got {a!r}")
        out.append(a)
    return tuple(out)


def _alpha_key(alpha: float) -> str:
    return f"{alpha:g}"


def _evaluate_sweep_task(
    records: Sequence[Mapping[str, Any]],
    vectors_map: Mapping[str, tuple[float, ...]],
    modernbert_map: Mapping[str, Mapping[str, Any]],
    *,
    neg_variant: str,
    neg_label: str,
    pos_variant: str,
    pos_label: str,
    alphas: Sequence[float],
    seed: int,
    epochs: int,
    learning_rate: float,
    l2: float,
    batch_size: int,
    hidden: int,
) -> dict[str, Any]:
    """Evaluate baselines + block_l2 alpha sweeps (with and without ModernBERT epistemic features)."""
    # (ex_id, doc_id, label, emb, style_vec, epistemic_vec)
    train_items: list[
        tuple[str, str, str, tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    ] = []
    held_items: list[
        tuple[str, str, str, tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    ] = []
    train_docs: set[str] = set()
    held_docs: set[str] = set()

    for rec in records:
        node_id = str(rec["node_id"])
        doc_id = str(rec["document_id"])
        split = str(rec["split"])
        for variant, label in ((neg_variant, neg_label), (pos_variant, pos_label)):
            ex_id = f"{node_id}::{variant}"
            emb = vectors_map.get(ex_id)
            if emb is None:
                raise ValueError(f"missing embedding for {ex_id!r}")
            mb = modernbert_map.get(ex_id)
            if mb is None:
                raise ValueError(f"missing ModernBERT epistemic features for {ex_id!r}")
            if mb["node_id"] != node_id or mb["document_id"] != doc_id:
                raise ValueError(
                    f"alignment mismatch for {ex_id!r}: expected ({node_id!r}, {doc_id!r}), "
                    f"got ({mb['node_id']!r}, {mb['document_id']!r})"
                )
            if mb["variant"] != variant or mb["split"] != split:
                raise ValueError(
                    f"variant/split mismatch for {ex_id!r}: expected ({variant!r}, {split!r}), "
                    f"got ({mb['variant']!r}, {mb['split']!r})"
                )
            sty = style_feature_vector(str(rec[f"{variant}_text"]))
            epi = tuple(mb["role_probs"]) + tuple(mb["mark_probs"])
            entry = (ex_id, doc_id, label, emb, sty, epi)
            if split == "train":
                train_items.append(entry)
                train_docs.add(doc_id)
            elif split == "held_out":
                held_items.append(entry)
                held_docs.add(doc_id)
            else:
                raise ValueError(f"unexpected split value {split!r}")

    if not train_items or not held_items:
        raise ValueError("both train and held_out splits must be non-empty")
    if train_docs & held_docs:
        raise ValueError("document leakage detected between train and held_out")

    # Fit all scalers strictly on train split (zero held-out leakage)
    style_scaler = StyleFeatureScaler().fit([item[4] for item in train_items])
    epi_scaler = StyleFeatureScaler().fit([item[5] for item in train_items])
    combo_scaler = StyleFeatureScaler().fit(
        [item[4] + item[5] for item in train_items]
    )

    train_rows = [
        (ex_id, doc_id, label, "register") for ex_id, doc_id, label, _, _, _ in train_items
    ]
    held_rows = [
        (ex_id, doc_id, label, "register") for ex_id, doc_id, label, _, _, _ in held_items
    ]

    def _run_models(
        tr_vecs: Mapping[str, Sequence[float]],
        ho_vecs: Mapping[str, Sequence[float]],
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for model_kind in ("logreg", "mlp"):
            out[model_kind] = evaluate_binary_arm(
                train_rows,
                tr_vecs,
                held_rows,
                ho_vecs,
                positive_label=pos_label,
                negative_label=neg_label,
                model_kind=model_kind,
                seed=seed,
                epochs=epochs,
                learning_rate=learning_rate,
                l2=l2,
                batch_size=batch_size,
                hidden=hidden,
            )
        return out

    # Pre-scale train and held-out blocks
    tr_style = {ex_id: style_scaler.transform(sty) for ex_id, _, _, _, sty, _ in train_items}
    ho_style = {ex_id: style_scaler.transform(sty) for ex_id, _, _, _, sty, _ in held_items}
    tr_epi = {ex_id: epi_scaler.transform(epi) for ex_id, _, _, _, _, epi in train_items}
    ho_epi = {ex_id: epi_scaler.transform(epi) for ex_id, _, _, _, _, epi in held_items}
    tr_combo = {
        ex_id: combo_scaler.transform(sty + epi)
        for ex_id, _, _, _, sty, epi in train_items
    }
    ho_combo = {
        ex_id: combo_scaler.transform(sty + epi)
        for ex_id, _, _, _, sty, epi in held_items
    }

    baselines: dict[str, Any] = {
        "bge_m3_only": _run_models(
            {ex_id: arm_a_bge_m3(emb, None, level=SENTENCE_LEVEL) for ex_id, _, _, emb, _, _ in train_items},
            {ex_id: arm_a_bge_m3(emb, None, level=SENTENCE_LEVEL) for ex_id, _, _, emb, _, _ in held_items},
        ),
        "style_features_only": _run_models(
            {ex_id: arm_b_style_features(None, tr_style[ex_id], level=SENTENCE_LEVEL) for ex_id, _, _, _, _, _ in train_items},
            {ex_id: arm_b_style_features(None, ho_style[ex_id], level=SENTENCE_LEVEL) for ex_id, _, _, _, _, _ in held_items},
        ),
        "modernbert_epistemic_only": _run_models(
            {ex_id: arm_b_style_features(None, tr_epi[ex_id], level=SENTENCE_LEVEL) for ex_id, _, _, _, _, _ in train_items},
            {ex_id: arm_b_style_features(None, ho_epi[ex_id], level=SENTENCE_LEVEL) for ex_id, _, _, _, _, _ in held_items},
        ),
        "style_plus_modernbert_epistemic": _run_models(
            {ex_id: arm_b_style_features(None, tr_combo[ex_id], level=SENTENCE_LEVEL) for ex_id, _, _, _, _, _ in train_items},
            {ex_id: arm_b_style_features(None, ho_combo[ex_id], level=SENTENCE_LEVEL) for ex_id, _, _, _, _, _ in held_items},
        ),
    }

    sweep_style: dict[str, Any] = {}
    sweep_style_mb: dict[str, Any] = {}
    for alpha in alphas:
        akey = _alpha_key(alpha)
        sweep_style[akey] = _run_models(
            {
                ex_id: arm_d_block_l2_combined(
                    emb, tr_style[ex_id], alpha=alpha, level=SENTENCE_LEVEL
                )
                for ex_id, _, _, emb, _, _ in train_items
            },
            {
                ex_id: arm_d_block_l2_combined(
                    emb, ho_style[ex_id], alpha=alpha, level=SENTENCE_LEVEL
                )
                for ex_id, _, _, emb, _, _ in held_items
            },
        )
        sweep_style_mb[akey] = _run_models(
            {
                ex_id: arm_d_block_l2_combined(
                    emb, tr_combo[ex_id], alpha=alpha, level=SENTENCE_LEVEL
                )
                for ex_id, _, _, emb, _, _ in train_items
            },
            {
                ex_id: arm_d_block_l2_combined(
                    emb, ho_combo[ex_id], alpha=alpha, level=SENTENCE_LEVEL
                )
                for ex_id, _, _, emb, _, _ in held_items
            },
        )

    return {
        "negative_label": neg_label,
        "positive_label": pos_label,
        "train_documents": len(train_docs),
        "held_out_documents": len(held_docs),
        "train_examples": len(train_items),
        "held_out_examples": len(held_items),
        "zero_doc_leakage": True,
        "scaler_fit_split": "train_only",
        "baselines": baselines,
        "alpha_sweeps": {
            "bge_m3_plus_style_block_l2": sweep_style,
            "bge_m3_plus_style_and_modernbert_block_l2": sweep_style_mb,
        },
    }


def run_sweep_modernbert(
    *,
    input_dir: Path | str,
    modernbert_features: Path | str,
    out_dir: Path | str,
    alphas: Sequence[float] | str = DEFAULT_BLOCK_L2_ALPHAS,
    seed: int = 0,
    epochs: int = 200,
    learning_rate: float = 0.5,
    l2: float = 1e-4,
    batch_size: int = 32,
    hidden: int = 16,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Run CPU block_l2 alpha sweep + ModernBERT epistemic-marks evaluation and mark-shift report."""
    resolved_in = validate_readonly_distill_dir(input_dir)
    safe_out = validate_safe_out_dir(out_dir)
    if safe_out.resolve() == resolved_in.resolve():
        raise ValueError(
            f"refused: out_dir {safe_out} must not overwrite existing input_dir {resolved_in}"
        )
    alpha_tuple = _parse_alphas(alphas)

    t_start = time.perf_counter()
    rewrites_path = resolved_in / "rewrites.jsonl"
    vectors_path = resolved_in / "vectors.jsonl"
    records = [r for r in _load_rewrites_jsonl(rewrites_path) if r.get("status") == "ok"]
    if not records:
        raise ValueError("no status=='ok' rewrite records available for sweep")
    vectors_map = _load_vectors_map(vectors_path)
    role_names, mark_names, mb_map, mb_meta = _load_modernbert_features_file(
        Path(modernbert_features)
    )

    task_fc = _evaluate_sweep_task(
        records,
        vectors_map,
        mb_map,
        neg_variant="formal",
        neg_label="formal_technical",
        pos_variant="casual",
        pos_label="casual_colloquial",
        alphas=alpha_tuple,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        batch_size=batch_size,
        hidden=hidden,
    )
    task_cn = _evaluate_sweep_task(
        records,
        vectors_map,
        mb_map,
        neg_variant="original",
        neg_label=CORPUS_LABEL,
        pos_variant="neutral",
        pos_label=LLM_LABEL,
        alphas=alpha_tuple,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        batch_size=batch_size,
        hidden=hidden,
    )

    # Per-mark Cohen's d shift reports for all 8 G-04 marks (no aggregate metric, I8)
    formal_marks = [mb_map[f"{r['node_id']}::formal"]["mark_probs"] for r in records]
    casual_marks = [mb_map[f"{r['node_id']}::casual"]["mark_probs"] for r in records]
    orig_marks = [mb_map[f"{r['node_id']}::original"]["mark_probs"] for r in records]
    neutral_marks = [mb_map[f"{r['node_id']}::neutral"]["mark_probs"] for r in records]

    mark_shift_fc = compute_mark_shift_report(mark_names, formal_marks, casual_marks)
    mark_shift_cn = compute_mark_shift_report(mark_names, orig_marks, neutral_marks)

    # Invariant I2 check
    i2_verified = False
    try:
        arm_d_block_l2_combined((1.0, 0.0), (1.0, 0.0), alpha=0.5, level="block")
    except CrossLevelError:
        i2_verified = True

    # Invariant I6 check: G-06 default-OFF -> 0 signals emitted under default_flags()
    flags = default_flags()
    g06_flag_enabled = bool(flags["register_fit"].enabled)
    held_out_records = [r for r in records if r.get("split") == "held_out"]
    emitted_signals = 0
    for rec in held_out_records:
        assessment = RegisterClassifierAssessment(
            node_id=str(rec["node_id"]),
            level=SENTENCE_LEVEL,
            p_corpus=0.5,
            p_llm=0.5,
            predicted_source=LLM_LABEL,
            confidence=0.5,
            document_support=max(1, task_cn["train_documents"]),
            sufficient_support=True,
        )
        sig = emit_classifier_signal(
            assessment,
            computed_at=_utc_now_iso(),
            flags=flags,
        )
        if sig is not None:
            emitted_signals += 1
    i6_verified = (not g06_flag_enabled) and (emitted_signals == 0)

    elapsed_s = round(time.perf_counter() - t_start, 4)
    resolved_lease = gq_lease_id or _current_gq_lease_id()

    summary: dict[str, Any] = {
        "schema": "rg03-modernbert-alpha-sweep-summary/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "alphas": list(alpha_tuple),
        "style_feature_names": list(STYLE_FEATURE_NAMES),
        "role_names": list(role_names),
        "mark_names": list(mark_names),
        "hyperparams": {
            "seed": seed,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "l2": l2,
            "batch_size": batch_size,
            "hidden": hidden,
        },
        "provenance": {
            "input_rewrites_jsonl": {
                "path": str(rewrites_path),
                "sha256": _sha256_file(rewrites_path),
                "bytes": rewrites_path.stat().st_size,
            },
            "input_vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "bytes": vectors_path.stat().st_size,
            },
            "modernbert_features": mb_meta,
            "sweep": {
                "gq_lease_id": resolved_lease,
                "thread_caps": _thread_caps_env(),
                "elapsed_s": elapsed_s,
            },
        },
        "tasks": {
            "formal_vs_casual": task_fc,
            "corpus_vs_neutral_llm": task_cn,
        },
        "mark_shift_reports": {
            "formal_vs_casual": mark_shift_fc,
            "corpus_vs_neutral_llm": mark_shift_cn,
        },
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i4_signal_contracts_preserved": True,
            "i6_g06_default_off_verified": i6_verified,
            "i6_default_signals_emitted": emitted_signals,
            "g06_gate_passed": False,
            "i8_d197_no_aggregate_metric": True,
            "i9_offline_local_only": True,
            "private_corpus_touched": False,
            "test_half_touched": False,
        },
        "computed_at": _utc_now_iso(),
    }

    out_path = safe_out / "sweep_summary.json"
    _write_json_atomic(out_path, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RG-03 live style-features vs BAAI/bge-m3 register classification pilot."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Sample public OOD sentences and generate rewrites.")
    p_gen.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    p_gen.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    p_gen.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p_gen.add_argument("--base-url", default=None)
    p_gen.add_argument("--model", required=True)
    p_gen.add_argument("--count", "--sample-size", dest="count", type=int, default=60)
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--held-out-fraction", type=float, default=0.2)
    p_gen.add_argument("--max-tokens", type=int, default=256)
    p_gen.add_argument("--temperature", type=float, default=0.0)

    p_emb = sub.add_parser("embed", help="Embed original and rewritten sentences with BAAI/bge-m3.")
    p_emb.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p_emb.add_argument("--model-id", default=DEFAULT_BGE_M3_MODEL_ID)
    p_emb.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    p_emb.add_argument("--batch-size", type=int, default=64)
    p_emb.add_argument("--max-length", type=int, default=512)

    p_eval = sub.add_parser("evaluate", help="Evaluate 4 feature arms on train/held-out split.")
    p_eval.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.add_argument("--epochs", type=int, default=200)
    p_eval.add_argument("--learning-rate", type=float, default=0.5)
    p_eval.add_argument("--l2", type=float, default=1e-4)
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--hidden", type=int, default=16)
    p_eval.add_argument("--block-l2-alpha", type=float, default=0.5)

    p_mb = sub.add_parser(
        "score-modernbert",
        help="Run ModernBertFastPathScorer on rewrites.jsonl (counts/probs-only JSON).",
    )
    p_mb.add_argument("--input-dir", default=str(DEFAULT_OUT_DIR))
    p_mb.add_argument("--hf-model-dir", default=str(DEFAULT_HF_MODEL_DIR))
    p_mb.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p_mb.add_argument("--precision", default=None, choices=("bf16", "fp32"))
    p_mb.add_argument("--operating-point", default="strict_5pct")
    p_mb.add_argument("--out-dir", required=True)
    p_mb.add_argument("--gq-lease-id", default=None)

    p_sw = sub.add_parser(
        "sweep-modernbert",
        help="Run CPU block_l2 alpha sweep + ModernBERT epistemic-marks evaluation.",
    )
    p_sw.add_argument("--input-dir", default=str(DEFAULT_OUT_DIR))
    p_sw.add_argument("--modernbert-features", required=True)
    p_sw.add_argument("--out-dir", required=True)
    p_sw.add_argument(
        "--alphas",
        default=",".join(_alpha_key(a) for a in DEFAULT_BLOCK_L2_ALPHAS),
    )
    p_sw.add_argument("--seed", type=int, default=0)
    p_sw.add_argument("--epochs", type=int, default=200)
    p_sw.add_argument("--learning-rate", type=float, default=0.5)
    p_sw.add_argument("--l2", type=float, default=1e-4)
    p_sw.add_argument("--batch-size", type=int, default=32)
    p_sw.add_argument("--hidden", type=int, default=16)
    p_sw.add_argument("--gq-lease-id", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "generate":
        meta = run_generate(
            public_jsonl=args.public_jsonl,
            distill_dir=args.distill_dir,
            out_dir=args.out,
            base_url=args.base_url,
            model=args.model,
            count=args.count,
            seed=args.seed,
            held_out_fraction=args.held_out_fraction,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        print(json.dumps(meta, sort_keys=True, indent=2))
        return 0
    if args.command == "embed":
        meta = run_embed(
            out_dir=args.out,
            model_id=args.model_id,
            precision=args.precision,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        print(json.dumps(meta, sort_keys=True, indent=2))
        return 0
    if args.command == "evaluate":
        summary = run_evaluate(
            out_dir=args.out,
            seed=args.seed,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            l2=args.l2,
            batch_size=args.batch_size,
            hidden=args.hidden,
            block_l2_alpha=args.block_l2_alpha,
        )
        print(json.dumps(summary, sort_keys=True, indent=2))
        return 0
    if args.command == "score-modernbert":
        payload = run_score_modernbert(
            input_dir=args.input_dir,
            hf_model_dir=args.hf_model_dir,
            device=args.device,
            precision=args.precision,
            out_dir=args.out_dir,
            operating_point=args.operating_point,
            gq_lease_id=args.gq_lease_id,
        )
        # Print counts/metadata summary only (never raw feature dump)
        print(
            json.dumps(
                {k: v for k, v in payload.items() if k != "features"},
                sort_keys=True,
                indent=2,
            )
        )
        return 0
    if args.command == "sweep-modernbert":
        summary = run_sweep_modernbert(
            input_dir=args.input_dir,
            modernbert_features=args.modernbert_features,
            out_dir=args.out_dir,
            alphas=args.alphas,
            seed=args.seed,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            l2=args.l2,
            batch_size=args.batch_size,
            hidden=args.hidden,
            gq_lease_id=args.gq_lease_id,
        )
        print(json.dumps(summary, sort_keys=True, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
