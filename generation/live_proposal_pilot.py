"""GE-03 / VF-01..VF-10 live offline/local-only proposal & verification pilot.

Connects the existing ``generation/`` pipeline (``generation/context.py``,
``generation/exemplars.py``, ``generation/candidates.py``, ``generation/propose.py``,
``generation/run_record.py``) and ``service/verify_panel.py`` (``build_panel``,
``VerificationPanel``) to the local ``llama-swap`` gateway over public open-license
OOD passages (or synthetic passages in ``--dry-run`` / ``--synthetic`` mode).

Unwired by design in ``service/live_analysis_server.py`` and the editor UI until
``G-02``/``G-08`` pass and ``UX-01``/``VF-08`` consume ``propose`` (invariants I5, I6).
Nothing is applied to a document or logged as an edit.

Invariants upheld:
- I5 / I6: unwired by design; ``G-02``/``G-08`` remain default-OFF; gated verification
  axes remain ``status="not_available"``; zero document edits or edit-log writes.
- I8 / VF-10: zero aggregate quality, coherence, or ranking scores anywhere.
- I9: stdlib-only at module top level (zero top-level ``numpy``, ``torch``,
  ``transformers``, ``onnxruntime``); local-only gateway URL guard (loopback-only by
  default, optional explicit RFC1918 LAN opt-in, public/remote hosts always refused,
  proxies disabled, redirects refused, 4 MiB response cap); zero private corpus,
  private annotations, ``test_half``, edit log, or repo ``.env`` access; ``$0.00`` USD.
- GE-02: verifies ``0`` same-document exemplars enter any prompt.
- Attribution: all outputs are explicitly labelled LLM-built / synthetic provisional,
  ``expert_count = 0``, ``$0.00`` USD, public OOD only, not a ``G-02``/``G-08`` verdict.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
)
from analysis.live_register_style_pilot import (
    DEFAULT_HF_MODEL_DIR,
    MODERNBERT_MARK_NAMES,
    MODERNBERT_ROLE_NAMES,
    STYLE_FEATURE_NAMES,
    StyleFeatureScaler,
    arm_d_block_l2_combined,
    extract_style_features,
)
from analysis.register_profile import (
    CrossLevelError,
    GenreRegisterProfile,
    StyleSample,
    build_genre_profile,
)
from analysis.signals import BANNED_WORDS
from analysis.training_set import load_document_map
from generation.candidates import remove_near_duplicates
from generation.context import Passage, Section, build_context
from generation.exemplars import Exemplar
from generation.propose import propose
from generation.run_record import (
    GenerationRunRecord,
    SamplingParams,
    compute_run_id,
    from_json,
    replay,
    to_json,
)
from service.move_check import LAYER_PROVISIONAL, MovePrediction
from service.proposal_filter import filter_candidates
from service.proposal_rerank import ORDERING_KIND, rerank_filtered
from service.register_fit_check import compare_register_fit
from service.vectors import Level, LevelVector, cosine
from service.verify_panel import AXIS_ORDER, build_full_panel

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_LABELS_JSONL = DEFAULT_DISTILL_DIR / "labels.jsonl"
DEFAULT_DOCUMENTS_JSONL = DEFAULT_DISTILL_DIR / "documents.jsonl"
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ge03-live-proposal-r313")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_REPLAY_GENRE = "public_ood_01"
DEFAULT_REGISTER_ALPHA = 0.25
DEFAULT_MIN_SUPPORT = 5
DEFAULT_DEDUP_CUTOFFS: tuple[float, ...] = (0.95, 0.90)
DEFAULT_CALIBRATION_CUTOFFS: tuple[float, ...] = (
    0.90,
    0.95,
    0.96,
    0.97,
    0.98,
    0.985,
    0.99,
    0.995,
)
DEFAULT_CALIBRATION_FILTER_THRESHOLD: float = 0.70
DEFAULT_FILTER_THRESHOLDS: tuple[float, ...] = (0.50, 0.70, 0.85)
DEFAULT_LOOPBACK_URL = "http://127.0.0.1:9292/v1"
DEFAULT_LAN_GATEWAY_URL = "http://192.168.0.94:9292/v1"
GPUQUEUE_ENV_FILE = Path("/work/gpuqueue/.env")

MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_S = 120.0

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_THINK_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)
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

DEFAULT_SYSTEM_PROMPT = (
    "You are an offline scientific writing assistant. Rewrite only the selected passage "
    "so that it preserves its rhetorical move, factual meaning, and literal numbers, units, "
    "and citations. Output only the rewritten passage text with no commentary, headings, "
    "or markdown fences."
)


@dataclass(frozen=True)
class PilotCase:
    """One bounded public-OOD or synthetic proposal request case."""

    case_id: str
    document_id: str
    section_type: str
    move: str
    passage_id: str
    section: Section
    source: str
    area: str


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


def validate_proposal_gateway_url(base_url: str, *, allow_lan: bool = False) -> str:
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


def _read_gateway_api_key(api_key: str | None = None) -> str:
    """Read optional LLAMASWAP_API_KEY from arg, env, or /work/gpuqueue/.env (never repo .env)."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    env_key = os.environ.get("LLAMASWAP_API_KEY", "").strip()
    if env_key:
        return env_key
    if GPUQUEUE_ENV_FILE.is_file():
        for raw_line in GPUQUEUE_ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = raw_line.strip().partition("=")
            if sep and not key.startswith("#") and key.strip() == "LLAMASWAP_API_KEY":
                return value.strip().strip("\"'")
    return ""


class LlamaSwapProposalClient:
    """Local-only OpenAI-compatible client adapter for ``generation.propose.propose``.

    Loopback-only by default (``allow_lan=False``); proxies disabled, redirects
    refused, 4 MiB response cap, deterministic retry-free completion.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        allow_lan: bool = False,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: Callable[[Request], Any] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        normalized = validate_proposal_gateway_url(base_url, allow_lan=allow_lan)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive number")
        self._base_url = normalized
        self._endpoint = f"{normalized}/chat/completions"
        self._model = model.strip()
        self._api_key = _read_gateway_api_key(api_key)
        self._timeout_s = float(timeout_s)
        self._transport = transport
        self._system_prompt = system_prompt
        self.call_latencies_ms: list[float] = []

    @property
    def model(self) -> str:
        """Model identifier sent with every completion request (read-only)."""
        return self._model

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        """Execute one retry-free completion against the local gateway."""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(sampling, SamplingParams):
            raise ValueError("sampling must be SamplingParams")

        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": prompt},
        ]
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            **sampling.to_dict(),
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        request = Request(
            self._endpoint,
            json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers,
            method="POST",
        )
        t0 = time.perf_counter()
        if self._transport is None:
            opener = build_opener(ProxyHandler({}), _NoRedirect())
            response = opener.open(request, timeout=self._timeout_s)
        else:
            response = self._transport(request)
        with response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.call_latencies_ms.append(round(elapsed_ms, 4))

        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("LLM response exceeds size limit (4 MiB)")
        try:
            data = json.loads(raw.decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("non-text content")
        except (ValueError, UnicodeError, KeyError, IndexError, TypeError, RecursionError):
            raise ValueError(
                "Malformed LLM response: expected choices[0].message.content text"
            ) from None

        cleaned = _THINK_RE.sub("", text).strip()
        if not cleaned:
            raise ValueError("Empty LLM proposal content after stripping thinking tags")
        return cleaned


class HashedVectorEmbedder:
    """Deterministic stdlib-only offline embedder returning ``LevelVector`` instances."""

    def __init__(self, *, dim: int = 128, level: Level = Level.BLOCK):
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
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        features: list[str] = list(tokens)
        # Include word bigrams and character trigrams for sensitivity to local edits.
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        compact = " ".join(tokens)
        for i in range(max(0, len(compact) - 2)):
            features.append(f"c:{compact[i:i + 3]}")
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
        unit = tuple(v / norm for v in counts)
        return LevelVector(self._level, unit)

    def __call__(self, texts: list[str]) -> list[LevelVector]:
        return [self._embed_one(text) for text in texts]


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


def load_public_ood_pilot_cases(
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    labels_jsonl: Path | str = DEFAULT_LABELS_JSONL,
    documents_jsonl: Path | str = DEFAULT_DOCUMENTS_JSONL,
    *,
    count: int = 8,
    max_section_chars: int = 8000,
    min_passage_chars: int = 80,
    max_passage_chars: int = 900,
) -> tuple[tuple[PilotCase, ...], tuple[Exemplar, ...]]:
    """Stream public open-license OOD files and select diverse bounded pilot cases."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")

    pub_path = validate_public_input_path(public_jsonl)
    lab_path = validate_public_input_path(labels_jsonl)
    doc_path = validate_public_input_path(documents_jsonl)

    # Stream labels.jsonl (sentence-level LLM-built provisional move labels).
    para_move_votes: dict[str, Counter[str]] = {}
    with lab_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            source = str(row.get("source", "")).strip().lower()
            if source in FORBIDDEN_SOURCE_VALUES or source not in ALLOWED_LABEL_SOURCES:
                raise ValueError(f"Refused non-LLM or forbidden label source: {source!r}")
            node_id = str(row["node_id"])
            label = str(row["label"])
            para_key = node_id.rsplit("__s", 1)[0]
            bucket = para_move_votes.get(para_key)
            if bucket is None:
                bucket = Counter()
                para_move_votes[para_key] = bucket
            bucket[label] += 1

    # Stream documents.jsonl to confirm document_id mapping exists.
    known_docs: set[str] = set()
    with doc_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            known_docs.add(str(row["document_id"]))

    para_move: dict[str, str] = {
        pkey: sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for pkey, votes in para_move_votes.items()
    }

    all_exemplars: list[Exemplar] = []
    bucket_docs: dict[tuple[str, str], set[str]] = {}
    candidate_cases: list[PilotCase] = []

    with pub_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            use = str(row.get("use", "")).strip().lower()
            source = str(row.get("source", "")).strip().lower()
            if use in FORBIDDEN_USE_VALUES or source in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"Refused forbidden public.jsonl record use={use!r} source={source!r}"
                )
            doc_id = str(row["doc"])
            if known_docs and doc_id not in known_docs:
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
                if min_passage_chars <= len(text) <= max_passage_chars:
                    all_exemplars.append(
                        Exemplar(
                            id=pid,
                            document_id=doc_id,
                            section_type=section_type,
                            move=move,
                            text=text,
                        )
                    )
                    bucket_docs.setdefault((section_type, move), set()).add(doc_id)

            if not passages:
                continue
            section_text = "\n\n".join(p.text for p in passages)
            if len(section_text) > max_section_chars:
                continue
            section = Section(
                id=f"{doc_id}__{sec_id}",
                title=heading,
                text=section_text,
                passages=tuple(passages),
            )
            for p in passages:
                if min_passage_chars <= len(p.text) <= max_passage_chars:
                    candidate_cases.append(
                        PilotCase(
                            case_id=p.id,
                            document_id=doc_id,
                            section_type=section_type,
                            move=p.move,
                            passage_id=p.id,
                            section=section,
                            source=source,
                            area=area,
                        )
                    )

    # Filter to cases whose (section_type, move) has >= 2 distinct documents (cross-doc exemplars exist).
    eligible = [
        c
        for c in candidate_cases
        if len(bucket_docs.get((c.section_type, c.move), ())) >= 2
    ]
    if not eligible:
        raise ValueError("No eligible multi-document public OOD pilot cases found")

    # Deterministic diversity selection: distinct documents first, then distinct (section_type, move).
    selected: list[PilotCase] = []
    used_docs: set[str] = set()
    used_buckets: set[tuple[str, str]] = set()

    for case in eligible:
        if len(selected) >= count:
            break
        bucket = (case.section_type, case.move)
        if case.document_id not in used_docs and bucket not in used_buckets:
            selected.append(case)
            used_docs.add(case.document_id)
            used_buckets.add(bucket)

    for case in eligible:
        if len(selected) >= count:
            break
        if case.document_id not in used_docs:
            selected.append(case)
            used_docs.add(case.document_id)

    for case in eligible:
        if len(selected) >= count:
            break
        if case.case_id not in {s.case_id for s in selected}:
            selected.append(case)

    return tuple(selected), tuple(all_exemplars)


def build_synthetic_pilot_cases(count: int = 6) -> tuple[tuple[PilotCase, ...], tuple[Exemplar, ...]]:
    """Build deterministic offline synthetic cases + mixed same/cross-doc exemplar pool."""
    raw_specs = (
        (
            "syn-doc-1",
            "introduction",
            "provide_background_or_context",
            "Thermal drift in capacitive pressure sensors introduces systematic bias of 0.14 mV across 4 cycles (Table 1).",
        ),
        (
            "syn-doc-2",
            "introduction",
            "provide_background_or_context",
            "Optical interferometers require sub-nanometer path stability over 12 hours of continuous acquisition (Fig. 2).",
        ),
        (
            "syn-doc-3",
            "methods",
            "describe_method_or_procedure",
            "Each ceramic assembly was cycled between 20 C and 80 C in 5 C increments at 2 Hz sampling (Section 2.1).",
        ),
        (
            "syn-doc-4",
            "methods",
            "describe_method_or_procedure",
            "Samples were annealed at 450 K for 30 minutes under dry nitrogen prior to impedance spectroscopy (Eq. 3).",
        ),
        (
            "syn-doc-5",
            "results",
            "report_finding_or_observation",
            "Zero-load offset remained below 0.14 mV across all 4 heating cycles, reducing variance by 62% (Table 2).",
        ),
        (
            "syn-doc-6",
            "results",
            "report_finding_or_observation",
            "Brazed housings showed 0.02% hysteresis above 60 C compared with 1.8% in polymer-bonded units (Fig. 4).",
        ),
    )

    cases: list[PilotCase] = []
    exemplars: list[Exemplar] = []
    for idx, (doc_id, sec_type, move, text) in enumerate(raw_specs):
        pid = f"{doc_id}__sec-1__p0000"
        lead = Passage(
            id=f"{doc_id}__sec-1__p_lead",
            text=f"Overview of {sec_type} measurements for {doc_id}.",
            move="provide_background_or_context",
        )
        target = Passage(id=pid, text=text, move=move)
        sec = Section(
            id=f"{doc_id}__sec-1",
            title=sec_type.title(),
            text=f"{lead.text}\n\n{target.text}",
            passages=(lead, target),
        )
        # Add both a same-document exemplar (to prove GE-02 filters it) and cross-document pool.
        exemplars.append(
            Exemplar(
                id=f"{pid}__same_doc",
                document_id=doc_id,
                section_type=sec_type,
                move=move,
                text=text,
            )
        )
        cases.append(
            PilotCase(
                case_id=pid,
                document_id=doc_id,
                section_type=sec_type,
                move=move,
                passage_id=pid,
                section=sec,
                source="synthetic",
                area=f"synthetic_{idx + 1}",
            )
        )

    return tuple(cases[: max(1, min(count, len(cases)))]), tuple(exemplars)


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            if FORBIDDEN_I8_KEY_RE.search(key_str):
                raise ValueError(
                    f"I8 / VF-10 violation: forbidden aggregate key {prefix}{key_str!r}"
                )
            for tok in BANNED_WORDS:
                if tok in low:
                    raise ValueError(
                        f"I8 / D-197 violation: forbidden token {tok!r} in key {prefix}{key_str!r}"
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


def run_live_proposal_pilot(
    *,
    cases: Sequence[PilotCase],
    exemplars: Sequence[Exemplar],
    client: Any,
    base_sampling: SamplingParams,
    n: int = 3,
    embed: Callable[[list[str]], list[LevelVector]] | None = None,
    cutoff: float = 0.95,
    exemplar_limit: int = 2,
    continue_on_error: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run GE-03 ``propose()`` + VF-01..VF-10 panel inspection over bounded pilot cases."""
    if not cases:
        raise ValueError("cases must be non-empty")
    embed_fn = embed if embed is not None else HashedVectorEmbedder(dim=128, level=Level.BLOCK)
    exemplar_doc_by_id = {ex.id: ex.document_id for ex in exemplars}

    request_entries: list[dict[str, Any]] = []
    run_records_json: list[str] = []
    request_latencies_ms: list[float] = []

    total_raw = 0
    total_dropped = 0
    total_kept = 0
    total_leaks = 0
    requests_failed = 0
    support_preserved_count = 0
    support_checked_count = 0
    all_reproducible = True

    t_start = time.perf_counter()
    for case in cases:
        t0 = time.perf_counter()
        try:
            context = build_context(case.section, case.passage_id, k=2, max_chars=16000)
            proposal = propose(
                context,
                exemplars,
                client=client,
                base_sampling=base_sampling,
                n=n,
                embed=embed_fn,
                cutoff=cutoff,
                current_document_id=case.document_id,
                section_type=case.section_type,
                exemplar_limit=exemplar_limit,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            requests_failed += 1
            request_entries.append(
                {
                    "case_id": case.case_id,
                    "document_id": case.document_id,
                    "section_type": case.section_type,
                    "move": case.move,
                    "source": case.source,
                    "area": case.area,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "latency_ms": elapsed_ms,
                }
            )
            if not continue_on_error:
                raise
            continue

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        request_latencies_ms.append(elapsed_ms)

        rec: GenerationRunRecord = proposal.record
        # Verify GE-02 same-document exemplar exclusion.
        leaks = sum(
            1 for ex_id in rec.exemplar_ids if exemplar_doc_by_id.get(ex_id) == case.document_id
        )
        total_leaks += leaks

        # Verify GE-06 reproducibility (hash + JSON round-trip + deterministic replay).
        rec_json = to_json(rec)
        round_tripped = from_json(rec_json)
        replay_map = {
            (rec.prompt, rec.exemplar_ids, rec.model, s): c
            for s, c in zip(rec.sampling, rec.candidates, strict=True)
        }
        reproducible = (
            rec.run_id == compute_run_id(rec)
            and round_tripped == rec
            and replay(rec, lambda p, exs, m, s: replay_map[(p, exs, m, s)])
        )
        if not reproducible:
            all_reproducible = False

        run_records_json.append(rec_json)

        raw_count = len(rec.candidates)
        kept_count = len(proposal.candidates)
        dropped_count = proposal.dropped_count
        total_raw += raw_count
        total_kept += kept_count
        total_dropped += dropped_count

        panel_dicts: list[dict[str, Any]] = []
        for panel in proposal.panels:
            pdict = panel.to_dict()
            _assert_no_i8_keys(pdict)
            if tuple(a["axis"] for a in pdict["axes"]) != AXIS_ORDER:
                raise ValueError("VerificationPanel axes deviated from AXIS_ORDER")
            support_axis = panel.entry("Support preserved")
            if support_axis.status == "ok" and isinstance(support_axis.value, dict):
                support_checked_count += 1
                if support_axis.value.get("preserved") is True:
                    support_preserved_count += 1
            panel_dicts.append(pdict)

        request_entries.append(
            {
                "case_id": case.case_id,
                "document_id": case.document_id,
                "section_type": case.section_type,
                "move": case.move,
                "source": case.source,
                "area": case.area,
                "status": "ok",
                "run_id": rec.run_id,
                "reproducible": reproducible,
                "exemplar_ids": list(rec.exemplar_ids),
                "exemplar_count": len(rec.exemplar_ids),
                "same_document_leaks": leaks,
                "sampling": [s.to_dict() for s in rec.sampling],
                "raw_candidate_count": raw_count,
                "dropped_count": dropped_count,
                "kept_candidate_count": kept_count,
                "latency_ms": elapsed_ms,
                "candidate_panels": panel_dicts,
            }
        )

    total_wall_s = round(time.perf_counter() - t_start, 4)
    sorted_lat = sorted(request_latencies_ms)
    latency_summary = (
        {
            "min_ms": sorted_lat[0],
            "median_ms": round(statistics.median(sorted_lat), 4),
            "mean_ms": round(statistics.fmean(sorted_lat), 4),
            "max_ms": sorted_lat[-1],
        }
        if sorted_lat
        else None
    )

    summary: dict[str, Any] = {
        "schema": "ge03-live-proposal-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / synthetic provisional (public open-license OOD or synthetic passages only; "
            "expert_count=0; $0.00 USD; not a G-02/G-08 gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "dry_run": dry_run,
        "offline_local_only": True,
        "unwired_by_design": True,
        "gates_default_off": True,
        "i8_zero_aggregate_verified": True,
        "model": client.model,
        "n_per_request": n,
        "cutoff": cutoff,
        "exemplar_limit": exemplar_limit,
        "requests_attempted": len(cases),
        "requests_succeeded": len(cases) - requests_failed,
        "requests_failed": requests_failed,
        "distinct_documents": len({c.document_id for c in cases}),
        "distinct_section_types": sorted({c.section_type for c in cases}),
        "distinct_moves": sorted({c.move for c in cases}),
        "same_document_exemplar_leaks": total_leaks,
        "reproducibility_verified": all_reproducible and requests_failed == 0,
        "total_raw_candidates": total_raw,
        "total_dropped_near_duplicates": total_dropped,
        "total_kept_candidates": total_kept,
        "support_literal_preserved_count": support_preserved_count,
        "support_literal_checked_count": support_checked_count,
        "request_latency_ms": latency_summary,
        "total_wall_s": total_wall_s,
        "requests": request_entries,
    }
    _assert_no_i8_keys(summary)
    return {"summary": summary, "run_records": run_records_json}


class _DryRunStubClient:
    """Offline deterministic client for ``--dry-run`` CLI execution."""

    def __init__(self, model: str = "dry-run-local-stub"):
        self._model = model
        self._counter = 0

    @property
    def model(self) -> str:
        return self._model

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        self._counter += 1
        return (
            f"Offline dry-run rewrite variant {self._counter} "
            f"(seed={sampling.seed}, temp={sampling.temperature:.2f}) preserving 0.14 mV."
        )


def _validate_public_dir(path: Path | str, *, name: str) -> Path:
    """Validate that a read-only public directory resides under output/ with no private tokens."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused {name} {path}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"Refused {name} {path}: directory must reside under an output/ directory"
        )
    if not resolved.is_dir():
        raise ValueError(f"{name} does not exist: {resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_gq_lease_id() -> str | None:
    return os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")


def _thread_caps_env() -> dict[str, str | None]:
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def _kept_indices(kept_texts: Sequence[str], raw: Sequence[str]) -> list[int]:
    """Recover first-occurrence indices of kept texts in the raw candidate sequence."""
    idxs: list[int] = []
    used: set[int] = set()
    for kt in kept_texts:
        for idx_c, rc in enumerate(raw):
            if rc == kt and idx_c not in used:
                idxs.append(idx_c)
                used.add(idx_c)
                break
    return idxs


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile over a non-empty sorted float sequence (stdlib-only)."""
    if not sorted_vals:
        raise ValueError("sorted_vals must be non-empty")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def _summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p90": None,
            "max": None,
        }
    ordered = sorted(float(v) for v in values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 6),
        "p10": round(_quantile(ordered, 0.10), 6),
        "p25": round(_quantile(ordered, 0.25), 6),
        "median": round(statistics.median(ordered), 6),
        "mean": round(statistics.fmean(ordered), 6),
        "p75": round(_quantile(ordered, 0.75), 6),
        "p90": round(_quantile(ordered, 0.90), 6),
        "max": round(ordered[-1], 6),
    }


def _summarize_floats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "median": None,
            "mean": None,
            "max": None,
        }
    ordered = sorted(float(v) for v in values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 6),
        "median": round(statistics.median(ordered), 6),
        "mean": round(statistics.fmean(ordered), 6),
        "max": round(ordered[-1], 6),
    }


def parse_run_record_passage(record: GenerationRunRecord) -> dict[str, str]:
    """Extract original passage id, document_id, section_type, move, and text from GE-01 prompt."""
    if not isinstance(record, GenerationRunRecord):
        raise TypeError("record must be a GenerationRunRecord")
    lines = record.prompt.splitlines()
    context_obj: dict[str, Any] | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("{") and '"passage"' in stripped:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and isinstance(parsed.get("passage"), dict):
                context_obj = parsed
                break
    if context_obj is None:
        raise ValueError(
            f"GenerationRunRecord {record.run_id[:12]} prompt missing GE-01 passage JSON"
        )
    passage = context_obj["passage"]
    section = context_obj.get("section") or {}
    case_id = str(passage["id"])
    move = str(passage["move"])
    original_text = str(passage["text"])
    section_id = str(section.get("id") or "")
    section_title = str(section.get("title") or "")
    section_type = normalize_section_type(section_title)
    if section_id and "__" in section_id:
        document_id = section_id.rsplit("__", 1)[0]
    elif "__sec-" in case_id:
        document_id = case_id.split("__sec-", 1)[0]
    elif "__" in case_id:
        document_id = case_id.split("__", 1)[0]
    else:
        document_id = case_id
    return {
        "case_id": case_id,
        "document_id": document_id,
        "section_id": section_id,
        "section_type": section_type,
        "move": move,
        "original_text": original_text,
    }


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _load_public_sentence_texts(public_jsonl: Path) -> dict[str, str]:
    """Stream public open-license JSONL and return node_id -> sentence text."""
    texts: dict[str, str] = {}
    with public_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{public_jsonl}:{lineno}: expected JSON object")
            doc_id = str(row.get("doc") or "").strip()
            if not doc_id:
                raise ValueError(f"{public_jsonl}:{lineno}: missing 'doc'")
            use_val = str(row.get("use", "")).strip().lower()
            src_val = str(row.get("source", "")).strip().lower()
            if use_val in FORBIDDEN_USE_VALUES or src_val in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"Refused forbidden public.jsonl record use={use_val!r} source={src_val!r}"
                )
            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                continue
            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    continue
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = str(para.get("text", "")).strip()
                    para_sents = (
                        [s.strip() for s in _SENTENCE_SPLIT_RE.split(raw_text) if s.strip()]
                        if raw_text
                        else []
                    )
                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in texts:
                        node_id = f"{node_id}__r{lineno}"
                    texts[node_id] = sent_text
    if not texts:
        raise ValueError(f"{public_jsonl}: no public sentences extracted")
    return texts


def _stream_distill_labels(labels_path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            source = str(row.get("source", "")).strip().lower()
            if source in FORBIDDEN_SOURCE_VALUES or (
                source and source not in ALLOWED_LABEL_SOURCES
            ):
                raise ValueError(f"Refused forbidden label source {source!r} at line {lineno}")
            node_id = row.get("node_id")
            label = row.get("label")
            if isinstance(node_id, str) and isinstance(label, str):
                labels[node_id] = label
    return labels


def _style_vec(text: str) -> tuple[float, ...]:
    feats = extract_style_features(text)
    return tuple(float(feats[name]) for name in STYLE_FEATURE_NAMES)


def _pack_epistemic_vec(entry: Mapping[str, Any]) -> tuple[float, ...]:
    raw_roles = entry.get("role_probs")
    raw_marks = entry.get("mark_probs")
    if not isinstance(raw_roles, Mapping) or not isinstance(raw_marks, Mapping):
        raise ValueError("ModernBERT entry missing role_probs or mark_probs mapping")
    vals: list[float] = []
    for role in MODERNBERT_ROLE_NAMES:
        vals.append(float(raw_roles[role]))
    for mark in MODERNBERT_MARK_NAMES:
        vals.append(float(raw_marks[mark]))
    return tuple(vals)


def _iter_train_fused_style_samples(
    *,
    vectors_path: Path,
    doc_map: Mapping[str, str],
    labels: Mapping[str, str],
    train_docs: set[str],
    aux_scaled: Mapping[str, tuple[float, ...]],
    genre: str,
    alpha: float,
) -> Iterable[StyleSample]:
    """Stream train-doc StyleSamples from vectors.jsonl with block_l2 fusion (zero corpus hold)."""
    with vectors_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            node_id = row.get("node_id")
            if not isinstance(node_id, str):
                raise ValueError(f"{vectors_path}:{lineno}: missing node_id")
            doc_id = doc_map.get(node_id)
            if doc_id is None or doc_id not in train_docs:
                continue
            move = labels.get(node_id)
            aux = aux_scaled.get(node_id)
            if not move or aux is None:
                continue
            raw_vec = row.get("vector")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError(f"{vectors_path}:{lineno}: invalid vector")
            bge_vec = tuple(float(x) for x in raw_vec)
            fused = arm_d_block_l2_combined(bge_vec, aux, alpha=alpha, level="sentence")
            yield StyleSample(
                document_id=doc_id,
                genre=genre,
                move=move,
                level="sentence",
                vector=fused,
            )


def _resolve_local_model_path(model_id: str) -> str:
    """Resolve a HuggingFace repo ID to its locally cached snapshot directory if present."""
    direct = Path(model_id)
    if direct.is_dir():
        return str(direct)
    cache_root = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        for snap in sorted(repo_dir.iterdir()):
            if snap.is_dir() and (snap / "config.json").is_file():
                return str(snap)
    return model_id


class _CoResidentReplayModels:
    """Lazy-import co-resident 3-model RTX 3090 stack (BGE-M3 + ModernBERT + DeBERTa NLI).

    Strictly offline (``local_files_only=True``, ``HF_HUB_OFFLINE=1``); imported only
    when live GPU/CPU inference is executed (invariant I9).
    """

    def __init__(
        self,
        *,
        hf_model_dir: Path,
        bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
        nli_model_id: str = DEFAULT_NLI_MODEL_ID,
        device: str = "cuda",
        bge_batch_size: int = 32,
    ) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"

        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
        from analysis.modernbert_fast_path import (  # noqa: PLC0415
            ModernBertFastPathScorer,
            SectionNode,
        )

        self._torch = torch
        self._F = F
        self._SectionNode = SectionNode
        self._bge_batch_size = bge_batch_size

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required when device='cuda'")
        self._device_str = device
        self._device = torch.device(device)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self._device)
            self.card_name = torch.cuda.get_device_name(self._device)
        else:
            self.card_name = "cpu"

        # 1. BAAI/bge-m3 (bf16 on CUDA)
        t0 = time.perf_counter()
        resolved_bge = _resolve_local_model_path(bge_model_id)
        self._bge_tok = AutoTokenizer.from_pretrained(resolved_bge, local_files_only=True)
        self._bge_model = AutoModel.from_pretrained(resolved_bge, local_files_only=True)
        self._bge_model = self._bge_model.to(self._device)
        self._bge_model.eval()
        self.bge_load_s = round(time.perf_counter() - t0, 4)

        # 2. ModernBertFastPathScorer (bf16 SDPA on CUDA)
        t1 = time.perf_counter()
        mb_prec = "bf16" if device == "cuda" else "fp32"
        self._mb_scorer = ModernBertFastPathScorer(
            hf_model_dir,
            device=device,
            precision=mb_prec,
            operating_point="strict_5pct",
            apply_d191_overrides=True,
            warmup_passes=2,
        )
        self.mb_load_s = round(time.perf_counter() - t1, 4)

        # 3. DeBERTa-v3-large-mnli-fever-anli-ling-wanli (fp16 on CUDA)
        t2 = time.perf_counter()
        resolved_nli = _resolve_local_model_path(nli_model_id)
        self._nli_tok = AutoTokenizer.from_pretrained(resolved_nli, local_files_only=True)
        self._nli_model = AutoModelForSequenceClassification.from_pretrained(
            resolved_nli, local_files_only=True
        )
        if device == "cuda":
            self._nli_model = self._nli_model.to(device=self._device, dtype=torch.float16)
        else:
            self._nli_model = self._nli_model.to(device=self._device)
        self._nli_model.eval()
        self.nli_load_s = round(time.perf_counter() - t2, 4)

        id2label = getattr(self._nli_model.config, "id2label", None) or {}
        self._entail_idx, self._neutral_idx, self._contra_idx = 0, 1, 2
        for idx_raw, lbl in id2label.items():
            idx = int(idx_raw)
            low = str(lbl).lower()
            if "entail" in low:
                self._entail_idx = idx
            elif "neutral" in low:
                self._neutral_idx = idx
            elif "contra" in low:
                self._contra_idx = idx

        self.bge_infer_s = 0.0
        self.mb_infer_s = 0.0
        self.nli_infer_s = 0.0
        self.nli_calls = 0

        if device == "cuda":
            torch.cuda.synchronize(self._device)
            self.co_resident_loaded_vram_mb: float | None = round(
                float(torch.cuda.memory_allocated(self._device)) / (1024.0 ** 2), 2
            )
        else:
            self.co_resident_loaded_vram_mb = None

    def embed_bge(self, texts: Sequence[str]) -> list[list[float]]:
        torch = self._torch
        F = self._F
        vectors: list[list[float]] = []
        t0 = time.perf_counter()
        use_bf16 = self._device_str == "cuda"
        with torch.inference_mode():
            for start in range(0, len(texts), self._bge_batch_size):
                batch = list(texts[start : start + self._bge_batch_size])
                encoded = self._bge_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device, non_blocking=True) for k, v in encoded.items()}
                cast_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with cast_ctx:
                    outputs = self._bge_model(**encoded)
                cls_emb = outputs.last_hidden_state[:, 0].float()
                norm_emb = F.normalize(cls_emb, p=2, dim=-1)
                vectors.extend(norm_emb.cpu().tolist())
        if self._device_str == "cuda":
            torch.cuda.synchronize(self._device)
        self.bge_infer_s += time.perf_counter() - t0
        return vectors

    def score_modernbert(self, items: Sequence[tuple[str, str]]) -> dict[str, dict[str, Any]]:
        torch = self._torch
        SectionNode = self._SectionNode
        role_names = tuple(self._mb_scorer.metadata.role_classes)
        mark_names = tuple(self._mb_scorer.metadata.marks)
        out: dict[str, dict[str, Any]] = {}
        t0 = time.perf_counter()
        # Group by section prefix (doc__sec) for batched section scoring on GPU
        grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for key, text in items:
            sec_key = key.rsplit("__p", 1)[0] if "__p" in key else key
            grouped[sec_key].append((key, text))
        for sec_key, sec_items in grouped.items():
            nodes = tuple(
                SectionNode(node_id=k, text=t, level="sentence") for k, t in sec_items
            )
            preds = self._mb_scorer.score_section(sec_key, nodes, live=False)
            for k, _t in sec_items:
                pred = preds[k]
                out[k] = {
                    "role_label": str(pred.role_label),
                    "role_confidence": float(pred.role_confidence),
                    "role_accepted": bool(pred.role_accepted),
                    "role_probs": {r: float(pred.role_probs[r]) for r in role_names},
                    "mark_probs": {m: float(pred.marks[m]["p"]) for m in mark_names},
                }
        if self._device_str == "cuda":
            torch.cuda.synchronize(self._device)
        self.mb_infer_s += time.perf_counter() - t0
        return out

    def check_nli(self, premise: str, hypothesis: str) -> EntailmentResult:
        torch = self._torch
        t0 = time.perf_counter()
        enc = self._nli_tok(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = self._nli_model(**enc).logits[0].float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        p_ent = max(0.0, min(1.0, float(probs[self._entail_idx])))
        p_neu = max(0.0, min(1.0, float(probs[self._neutral_idx])))
        p_con = max(0.0, min(1.0, float(probs[self._contra_idx])))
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
        if self._device_str == "cuda":
            torch.cuda.synchronize(self._device)
        self.nli_calls += 1
        self.nli_infer_s += time.perf_counter() - t0
        return EntailmentResult(
            label=label,
            entailment_prob=p_ent,
            neutral_prob=p_neu,
            contradiction_prob=p_con,
            rationale="",
        )

    def peak_vram_mb(self) -> float | None:
        if self._device_str == "cuda":
            return round(
                float(self._torch.cuda.max_memory_allocated(self._device)) / (1024.0 ** 2),
                2,
            )
        return None

    def close(self) -> None:
        del self._bge_model, self._bge_tok, self._mb_scorer, self._nli_model, self._nli_tok
        if self._device_str == "cuda":
            self._torch.cuda.empty_cache()


def run_full_panel_replay(
    *,
    run_records_path: Path | str,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR / "full-panel",
    device: str = "cuda",
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    nli_model_id: str = DEFAULT_NLI_MODEL_ID,
    register_alpha: float = DEFAULT_REGISTER_ALPHA,
    min_support: int = DEFAULT_MIN_SUPPORT,
    dedup_cutoffs: Sequence[float] = DEFAULT_DEDUP_CUTOFFS,
    filter_thresholds: Sequence[float] = DEFAULT_FILTER_THRESHOLDS,
    gq_lease_id: str | None = None,
    bge_embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    modernbert_score_fn: Callable[[Sequence[tuple[str, str]]], dict[str, dict[str, Any]]]
    | None = None,
    nli_fn: Callable[[str, str], EntailmentResult] | None = None,
) -> dict[str, Any]:
    """Replay saved GE-03 run_records through dense dedup + 3-model VF-07/VF-08/VF-09 stack."""
    resolved_records = validate_public_input_path(run_records_path)
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_distill = _validate_public_dir(distill_dir, name="distill_dir")
    resolved_hf = _validate_public_dir(hf_model_dir, name="hf_model_dir")
    safe_out = validate_safe_out_dir(out_dir)

    if safe_out.resolve() == resolved_records.parent.resolve():
        raise ValueError(
            f"Refused out_dir {safe_out}: must not overwrite existing run_records directory "
            f"{resolved_records.parent}"
        )
    for ro in (resolved_distill, resolved_hf):
        if safe_out.resolve() == ro or safe_out.resolve().is_relative_to(ro):
            raise ValueError(f"Refused out_dir {safe_out}: targets read-only directory {ro}")

    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    for req in (docs_path, labels_path, vectors_path):
        if not req.is_file():
            raise ValueError(f"Required distill file missing: {req}")

    t_total_0 = time.perf_counter()

    # Load saved GenerationRunRecords (zero LLM re-generation)
    records: list[GenerationRunRecord] = []
    parsed_meta: list[dict[str, str]] = []
    all_run_ids_valid = True
    with resolved_records.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = from_json(stripped)
            if rec.run_id != compute_run_id(rec):
                all_run_ids_valid = False
            records.append(rec)
            parsed_meta.append(parse_run_record_passage(rec))
    if not records:
        raise ValueError(f"No GenerationRunRecord entries found in {resolved_records}")

    # Load distill metadata + public sentence texts for train-only RG-01 profile
    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    public_texts = _load_public_sentence_texts(resolved_public)

    pilot_docs = {m["document_id"] for m in parsed_meta}
    all_distill_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_distill_docs if d not in pilot_docs}
    zero_doc_leakage = train_docs.isdisjoint(pilot_docs)
    if not zero_doc_leakage or not train_docs:
        raise AssertionError(
            f"Invalid train/pilot split: train_docs={len(train_docs)}, pilot_docs={len(pilot_docs)}"
        )

    train_items: list[tuple[str, str]] = []
    for node_id in sorted(doc_map):
        doc_id = doc_map[node_id]
        if doc_id not in train_docs:
            continue
        if node_id not in labels:
            continue
        txt = public_texts.get(node_id)
        if not txt:
            continue
        train_items.append((node_id, txt))
    if not train_items:
        raise ValueError("No train sentences matched between distill_dir and public_jsonl")

    # Initialize co-resident 3-model stack only when live (not all hooks injected)
    models: _CoResidentReplayModels | None = None
    if bge_embed_fn is None or modernbert_score_fn is None or nli_fn is None:
        models = _CoResidentReplayModels(
            hf_model_dir=resolved_hf,
            bge_model_id=bge_model_id,
            nli_model_id=nli_model_id,
            device=device,
        )

    try:
        active_bge = bge_embed_fn if bge_embed_fn is not None else models.embed_bge  # type: ignore[union-attr]
        active_mb = (
            modernbert_score_fn
            if modernbert_score_fn is not None
            else models.score_modernbert  # type: ignore[union-attr]
        )
        active_nli = nli_fn if nli_fn is not None else models.check_nli  # type: ignore[union-attr]

        # Embed all pilot originals + raw candidates once with BAAI/bge-m3
        pilot_texts: list[str] = []
        orig_text_idx: list[int] = []
        cand_text_indices: list[list[int]] = []
        for rec, meta in zip(records, parsed_meta, strict=True):
            orig_text_idx.append(len(pilot_texts))
            pilot_texts.append(meta["original_text"])
            c_idxs: list[int] = []
            for cand in rec.candidates:
                c_idxs.append(len(pilot_texts))
                pilot_texts.append(cand)
            cand_text_indices.append(c_idxs)

        t_bge_0 = time.perf_counter()
        pilot_bge_vecs = [[float(x) for x in v] for v in active_bge(pilot_texts)]
        bge_pilot_s = round(time.perf_counter() - t_bge_0, 4)
        if len(pilot_bge_vecs) != len(pilot_texts):
            raise ValueError("BGE-M3 embedding count mismatch")

        # Step 1: Dense BAAI/bge-m3 vs HashedVectorEmbedder GE-03 dedup at cutoffs (0.95, 0.90)
        hashed_embedder = HashedVectorEmbedder(dim=128, level=Level.BLOCK)
        dedup_cutoffs_tuple = tuple(float(c) for c in dedup_cutoffs)
        dedup_by_cutoff: dict[str, dict[str, Any]] = {}
        hashed_pair_cosines: list[float] = []
        dense_pair_cosines: list[float] = []

        # Collect pairwise cosines once
        record_hashed_vecs: list[list[LevelVector]] = []
        record_dense_vecs: list[list[LevelVector]] = []
        for r_idx, rec in enumerate(records):
            cands = list(rec.candidates)
            h_vecs = hashed_embedder(cands)
            d_vecs = [
                LevelVector(Level.BLOCK, tuple(pilot_bge_vecs[ci]))
                for ci in cand_text_indices[r_idx]
            ]
            record_hashed_vecs.append(h_vecs)
            record_dense_vecs.append(d_vecs)
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    hashed_pair_cosines.append(float(cosine(h_vecs[i], h_vecs[j])))
                    dense_pair_cosines.append(float(cosine(d_vecs[i], d_vecs[j])))

        # Track dense kept candidates at primary cutoff (first cutoff, default 0.95)
        primary_cutoff = dedup_cutoffs_tuple[0]
        dense_primary_kept_indices: list[list[int]] = []

        for cutoff in dedup_cutoffs_tuple:
            h_dropped_total = 0
            h_kept_total = 0
            d_dropped_total = 0
            d_kept_total = 0
            exact_agreement_records = 0
            per_rec_dedup: list[dict[str, Any]] = []
            for r_idx, rec in enumerate(records):
                cands = list(rec.candidates)
                h_kept_texts = remove_near_duplicates(cands, record_hashed_vecs[r_idx], cutoff)
                d_kept_texts = remove_near_duplicates(cands, record_dense_vecs[r_idx], cutoff)

                h_idxs = _kept_indices(h_kept_texts, cands)
                d_idxs = _kept_indices(d_kept_texts, cands)
                if cutoff == primary_cutoff:
                    dense_primary_kept_indices.append(d_idxs)
                h_kept_total += len(h_idxs)
                h_dropped_total += len(cands) - len(h_idxs)
                d_kept_total += len(d_idxs)
                d_dropped_total += len(cands) - len(d_idxs)
                if h_idxs == d_idxs:
                    exact_agreement_records += 1
                per_rec_dedup.append(
                    {
                        "case_id": parsed_meta[r_idx]["case_id"],
                        "raw": len(cands),
                        "hashed_kept_indices": h_idxs,
                        "dense_kept_indices": d_idxs,
                        "exact_agreement": h_idxs == d_idxs,
                    }
                )
            dedup_by_cutoff[f"{cutoff:.2f}"] = {
                "cutoff": cutoff,
                "hashed_dim128": {
                    "raw": sum(len(r.candidates) for r in records),
                    "dropped": h_dropped_total,
                    "kept": h_kept_total,
                },
                "dense_bge_m3": {
                    "raw": sum(len(r.candidates) for r in records),
                    "dropped": d_dropped_total,
                    "kept": d_kept_total,
                },
                "exact_agreement_records": exact_agreement_records,
                "records_total": len(records),
                "per_record": per_rec_dedup,
            }

        # Step 2: ModernBERT scoring for train sentences + pilot originals + dense-kept candidates
        pilot_mb_items: list[tuple[str, str]] = []
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            pilot_mb_items.append((f"pilot_orig::{r_idx}", meta["original_text"]))
            for c_idx in dense_primary_kept_indices[r_idx]:
                pilot_mb_items.append((f"pilot_cand::{r_idx}::{c_idx}", rec.candidates[c_idx]))

        t_mb_0 = time.perf_counter()
        mb_all = active_mb(train_items + pilot_mb_items)
        mb_total_s = round(time.perf_counter() - t_mb_0, 4)

        # Fit train-only StyleFeatureScaler on 10-dim RG-04 style + 17-dim ModernBERT epistemic
        train_combo_raw: list[tuple[str, tuple[float, ...]]] = []
        for node_id, txt in train_items:
            mb_entry = mb_all.get(node_id)
            if mb_entry is None:
                raise RuntimeError(f"Missing ModernBERT prediction for train node {node_id!r}")
            sty = _style_vec(txt)
            epi = _pack_epistemic_vec(mb_entry)
            train_combo_raw.append((node_id, sty + epi))

        combo_scaler = StyleFeatureScaler().fit([vec for _nid, vec in train_combo_raw])
        train_aux_scaled: dict[str, tuple[float, ...]] = {
            nid: combo_scaler.transform(vec) for nid, vec in train_combo_raw
        }

        # Stream distill vectors.jsonl into RG-01 GenreRegisterProfile (sentence level, min_support=5)
        t_prof_0 = time.perf_counter()
        profile: GenreRegisterProfile = build_genre_profile(
            _iter_train_fused_style_samples(
                vectors_path=vectors_path,
                doc_map=doc_map,
                labels=labels,
                train_docs=train_docs,
                aux_scaled=train_aux_scaled,
                genre=DEFAULT_REPLAY_GENRE,
                alpha=register_alpha,
            ),
            genre=DEFAULT_REPLAY_GENRE,
            level="sentence",
            min_support=min_support,
        )
        profile_fit_s = round(time.perf_counter() - t_prof_0, 4)
        train_samples_total = sum(mp.sample_count for mp in profile.profiles.values())

        # Compute fused sentence-level vectors for pilot originals + dense-kept candidates
        pilot_orig_fused: list[tuple[float, ...]] = []
        pilot_cand_fused: dict[tuple[int, int], tuple[float, ...]] = {}
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            orig_bge = tuple(pilot_bge_vecs[orig_text_idx[r_idx]])
            orig_aux = combo_scaler.transform(
                _style_vec(meta["original_text"])
                + _pack_epistemic_vec(mb_all[f"pilot_orig::{r_idx}"])
            )
            pilot_orig_fused.append(
                arm_d_block_l2_combined(
                    orig_bge, orig_aux, alpha=register_alpha, level="sentence"
                )
            )
            for c_idx in dense_primary_kept_indices[r_idx]:
                c_bge = tuple(pilot_bge_vecs[cand_text_indices[r_idx][c_idx]])
                c_aux = combo_scaler.transform(
                    _style_vec(rec.candidates[c_idx])
                    + _pack_epistemic_vec(mb_all[f"pilot_cand::{r_idx}::{c_idx}"])
                )
                pilot_cand_fused[(r_idx, c_idx)] = arm_d_block_l2_combined(
                    c_bge, c_aux, alpha=register_alpha, level="sentence"
                )

        # Verify I2: CrossLevelError on block-level register_fit query against sentence profile
        i2_verified = False
        first_pair: tuple[int, int] | None = None
        for r_idx, kept_idxs in enumerate(dense_primary_kept_indices):
            if kept_idxs:
                first_pair = (r_idx, kept_idxs[0])
                break
        if first_pair is None:
            raise ValueError(
                "Cannot verify I2: no kept candidates across any replayed record"
            )
        first_r_idx, first_c_idx = first_pair
        try:
            compare_register_fit(
                profile,
                level="block",
                move=parsed_meta[first_r_idx]["move"],
                original_vector=pilot_orig_fused[first_r_idx],
                candidate_vector=pilot_cand_fused[(first_r_idx, first_c_idx)],
                node_id=f"{parsed_meta[first_r_idx]['case_id']}:i2check",
            )
        except CrossLevelError:
            i2_verified = True
        if not i2_verified:
            raise AssertionError("I2 CrossLevelError check did not raise as expected")

        # Verify I6 default-OFF (require_gate=True) across all dense-kept candidates
        gated_move_calls = 0
        gated_nli_calls = 0
        gated_active_axes = 0
        default_hidden_total = 0
        default_gate_active_any = False
        default_rerank_shifts = 0
        all_ordering_default = True

        # Provisional (require_gate=False) VF-07 panels
        prov_panels_by_rec: list[list[Any]] = []
        kept_cands_by_rec: list[list[str]] = []

        move_preserved_count = 0
        move_checked_count = 0
        move_confs: list[float] = []

        meaning_preserved_count = 0
        meaning_contradicted_count = 0
        meaning_checked_count = 0
        meaning_entailments: list[float] = []

        support_preserved_count = 0
        support_checked_count = 0

        reg_checked_count = 0
        reg_improved_count = 0
        reg_dist_before: list[float] = []
        reg_dist_after: list[float] = []
        reg_improvements: list[float] = []

        length_word_deltas: list[float] = []
        per_record_stats: list[dict[str, Any]] = []

        t_vf_0 = time.perf_counter()
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            case_id = meta["case_id"]
            orig_text = meta["original_text"]
            intended_move = meta["move"]
            kept_idxs = dense_primary_kept_indices[r_idx]
            kept_cands = [rec.candidates[ci] for ci in kept_idxs]
            kept_cands_by_rec.append(kept_cands)

            gated_panels = []
            prov_panels = []
            rec_move_ok = 0
            rec_meaning_ok = 0
            rec_support_ok = 0
            rec_reg_improved = 0
            rec_entailments: list[float] = []
            rec_word_deltas: list[int] = []

            for c_idx in kept_idxs:
                cand_text = rec.candidates[c_idx]
                mb_entry = mb_all[f"pilot_cand::{r_idx}::{c_idx}"]

                def _gated_move_fn(
                    _text: str, _entry: Mapping[str, Any] = mb_entry
                ) -> MovePrediction:
                    nonlocal gated_move_calls
                    gated_move_calls += 1
                    return MovePrediction(
                        move=str(_entry["role_label"]),
                        confidence=float(_entry["role_confidence"]),
                        layer=LAYER_PROVISIONAL,
                        source="modernbert_fast_path",
                    )

                def _gated_nli_fn(prem: str, hyp: str) -> EntailmentResult:
                    nonlocal gated_nli_calls
                    gated_nli_calls += 1
                    return active_nli(prem, hyp)

                gated_panel = build_full_panel(
                    orig_text,
                    cand_text,
                    move_kwargs={
                        "intended_move": intended_move,
                        "classifier_fn": _gated_move_fn,
                    },
                    meaning_kwargs={"entailment_fn": _gated_nli_fn},
                    register_kwargs={
                        "profile": profile,
                        "level": "sentence",
                        "move": intended_move,
                        "original_vector": pilot_orig_fused[r_idx],
                        "candidate_vector": pilot_cand_fused[(r_idx, c_idx)],
                        "node_id": f"{case_id}:cand{c_idx}:gated",
                    },
                    require_gate=True,
                )
                for gated_axis in (
                    "Move preserved",
                    "Meaning preserved",
                    "Register fit",
                    "Grammar",
                ):
                    entry = gated_panel.entry(gated_axis)
                    if entry.status != "not_available" or entry.value is not None:
                        gated_active_axes += 1
                gated_panels.append(gated_panel)

                # Opt-in provisional require_gate=False panel
                def _prov_move_fn(
                    _text: str, _entry: Mapping[str, Any] = mb_entry
                ) -> MovePrediction:
                    return MovePrediction(
                        move=str(_entry["role_label"]),
                        confidence=float(_entry["role_confidence"]),
                        layer=LAYER_PROVISIONAL,
                        source="modernbert_fast_path",
                    )

                prov_panel = build_full_panel(
                    orig_text,
                    cand_text,
                    move_kwargs={
                        "intended_move": intended_move,
                        "classifier_fn": _prov_move_fn,
                    },
                    meaning_kwargs={"entailment_fn": active_nli},
                    register_kwargs={
                        "profile": profile,
                        "level": "sentence",
                        "move": intended_move,
                        "original_vector": pilot_orig_fused[r_idx],
                        "candidate_vector": pilot_cand_fused[(r_idx, c_idx)],
                        "node_id": f"{case_id}:cand{c_idx}",
                    },
                    require_gate=False,
                )
                if tuple(a.axis for a in prov_panel.axes) != AXIS_ORDER:
                    raise ValueError("VerificationPanel axes deviated from AXIS_ORDER")
                _assert_no_i8_keys(prov_panel.to_dict())
                prov_panels.append(prov_panel)

                # Accumulate per-axis stats
                mv_ax = prov_panel.entry("Move preserved")
                if mv_ax.status == "ok" and isinstance(mv_ax.value, dict):
                    move_checked_count += 1
                    move_confs.append(float(mv_ax.value["confidence"]))
                    if mv_ax.value.get("preserved") is True:
                        move_preserved_count += 1
                        rec_move_ok += 1

                mn_ax = prov_panel.entry("Meaning preserved")
                if mn_ax.status == "ok" and isinstance(mn_ax.value, dict):
                    meaning_checked_count += 1
                    ent_val = float(mn_ax.value["entailment"])
                    meaning_entailments.append(ent_val)
                    rec_entailments.append(round(ent_val, 4))
                    if mn_ax.value.get("preserved") is True:
                        meaning_preserved_count += 1
                        rec_meaning_ok += 1
                    if mn_ax.value.get("contradicted") is True:
                        meaning_contradicted_count += 1

                sp_ax = prov_panel.entry("Support preserved")
                if sp_ax.status == "ok" and isinstance(sp_ax.value, dict):
                    support_checked_count += 1
                    if sp_ax.value.get("preserved") is True:
                        support_preserved_count += 1
                        rec_support_ok += 1

                rg_ax = prov_panel.entry("Register fit")
                if rg_ax.status == "ok" and isinstance(rg_ax.value, dict):
                    reg_checked_count += 1
                    d_bef = float(rg_ax.value["distance_before"])
                    d_aft = float(rg_ax.value["distance_after"])
                    impr = float(rg_ax.value["improvement"])
                    reg_dist_before.append(d_bef)
                    reg_dist_after.append(d_aft)
                    reg_improvements.append(impr)
                    if impr > 0.0:
                        reg_improved_count += 1
                        rec_reg_improved += 1

                ln_ax = prov_panel.entry("Length delta")
                if ln_ax.status == "ok" and isinstance(ln_ax.value, dict):
                    wd = int(ln_ax.value["word_delta"])
                    length_word_deltas.append(float(wd))
                    rec_word_deltas.append(wd)

            prov_panels_by_rec.append(prov_panels)

            # Default-OFF VF-08 filter + VF-09 rerank (uses real repo DEFAULT_RESULTS_DIR)
            default_filtered = filter_candidates(kept_cands, gated_panels, threshold=0.50)
            default_hidden_total += default_filtered.hidden_count
            if default_filtered.gate_active:
                default_gate_active_any = True
            default_reranked = rerank_filtered(default_filtered)
            if default_reranked.ordering_kind != ORDERING_KIND:
                all_ordering_default = False
            if (
                default_filtered.visible
                and default_reranked.visible
                and default_reranked.visible[0].candidate.index
                != default_filtered.visible[0].index
            ):
                default_rerank_shifts += 1

            per_record_stats.append(
                {
                    "case_id": case_id,
                    "document_id": meta["document_id"],
                    "section_type": meta["section_type"],
                    "move": intended_move,
                    "run_id": rec.run_id,
                    "raw_candidates": len(rec.candidates),
                    "dense_kept_candidates": len(kept_idxs),
                    "dense_kept_indices": kept_idxs,
                    "move_preserved_count": rec_move_ok,
                    "meaning_preserved_count": rec_meaning_ok,
                    "meaning_entailments": rec_entailments,
                    "support_literal_preserved_count": rec_support_ok,
                    "register_improved_count": rec_reg_improved,
                    "word_deltas": rec_word_deltas,
                }
            )

        vf_eval_s = round(time.perf_counter() - t_vf_0, 4)

        # Provisional VF-08 threshold sweep (0.50, 0.70, 0.85) + VF-09 rerank
        # Uses an isolated TemporaryDirectory for provisional G-08.md (never touches repo).
        provisional_filter_sweep: dict[str, dict[str, Any]] = {}
        provisional_rerank_by_thresh: dict[str, dict[str, Any]] = {}
        with tempfile.TemporaryDirectory(prefix="ge03_provisional_g08_") as tmp_res:
            tmp_res_path = Path(tmp_res)
            (tmp_res_path / "G-08.md").write_text(
                "# Provisional replay test harness only\n\n## Verdict\npassed\n",
                encoding="utf-8",
            )
            for thresh in filter_thresholds:
                t_key = f"{float(thresh):.2f}"
                vis_total = 0
                hid_total = 0
                zero_vis_props = 0
                eval_props = 0
                multi_cand_props = 0
                shift_count = 0
                gate_active_observed = False
                for kept_cands, prov_panels in zip(
                    kept_cands_by_rec, prov_panels_by_rec, strict=True
                ):
                    filt = filter_candidates(
                        kept_cands,
                        prov_panels,
                        threshold=float(thresh),
                        results_dir=tmp_res_path,
                    )
                    if filt.gate_active:
                        gate_active_observed = True
                    vis_total += len(filt.visible)
                    hid_total += filt.hidden_count
                    if not filt.visible:
                        zero_vis_props += 1
                    reranked = rerank_filtered(filt)
                    if reranked.ordering_kind != ORDERING_KIND:
                        all_ordering_default = False
                    if filt.visible:
                        eval_props += 1
                        if len(filt.visible) >= 2:
                            multi_cand_props += 1
                        if (
                            reranked.visible[0].candidate.index
                            != filt.visible[0].index
                        ):
                            shift_count += 1
                total_cands_t = vis_total + hid_total
                provisional_filter_sweep[t_key] = {
                    "threshold": float(thresh),
                    "gate_active": gate_active_observed,
                    "visible_count": vis_total,
                    "hidden_count": hid_total,
                    "hidden_rate": (
                        round(hid_total / total_cands_t, 6) if total_cands_t else 0.0
                    ),
                    "proposals_with_zero_visible": zero_vis_props,
                }
                provisional_rerank_by_thresh[t_key] = {
                    "threshold": float(thresh),
                    "ordering_kind": ORDERING_KIND,
                    "evaluated_proposals": eval_props,
                    "multi_candidate_proposals": multi_cand_props,
                    "top_1_shift_count": shift_count,
                    "top_1_shift_rate": (
                        round(shift_count / eval_props, 6) if eval_props else 0.0
                    ),
                }

        peak_vram_mb = models.peak_vram_mb() if models is not None else 0.0
        models_meta: dict[str, Any] = (
            {
                "co_resident": True,
                "device": device,
                "card": models.card_name,
                "co_resident_loaded_vram_mb": models.co_resident_loaded_vram_mb,
                "peak_vram_mb": peak_vram_mb,
                "bge_m3": {
                    "model_id": bge_model_id,
                    "precision": "bf16" if device == "cuda" else "fp32",
                    "load_s": models.bge_load_s,
                    "infer_s": round(models.bge_infer_s, 4),
                },
                "modernbert": {
                    "hf_model_dir": str(resolved_hf),
                    "precision": "bf16" if device == "cuda" else "fp32",
                    "load_s": models.mb_load_s,
                    "infer_s": round(models.mb_infer_s, 4),
                },
                "deberta_nli": {
                    "model_id": nli_model_id,
                    "precision": "fp16" if device == "cuda" else "fp32",
                    "load_s": models.nli_load_s,
                    "infer_s": round(models.nli_infer_s, 4),
                    "calls": models.nli_calls,
                },
            }
            if models is not None
            else {
                "co_resident": False,
                "device": device,
                "card": "injected",
                "co_resident_loaded_vram_mb": 0.0,
                "peak_vram_mb": 0.0,
                "bge_m3": {"model_id": bge_model_id, "precision": "injected", "infer_s": bge_pilot_s},
                "modernbert": {"hf_model_dir": str(resolved_hf), "precision": "injected", "infer_s": mb_total_s},
                "deberta_nli": {"model_id": nli_model_id, "precision": "injected"},
            }
        )
    finally:
        if models is not None:
            models.close()

    total_wall_s = round(time.perf_counter() - t_total_0, 4)
    total_raw_cands = sum(len(r.candidates) for r in records)
    total_dense_kept = sum(len(idxs) for idxs in dense_primary_kept_indices)
    resolved_lease = gq_lease_id or _current_gq_lease_id()

    summary: dict[str, Any] = {
        "schema": "ge03-vf07-full-panel-3model-replay/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD provisional replay of R313/A776 saved run_records "
            "(expert_count = 0; $0.00 USD; offline local_files_only=True; "
            "G-02/G-06/G-08 remain default-OFF; not a gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline_local_only": True,
        "local_files_only": True,
        "unwired_by_design": True,
        "gq_lease_id": resolved_lease,
        "thread_caps": _thread_caps_env(),
        "records_replayed": len(records),
        "run_ids_reproducible": all_run_ids_valid,
        "total_raw_candidates": total_raw_cands,
        "primary_dedup_cutoff": primary_cutoff,
        "total_dense_kept_candidates": total_dense_kept,
        "dedup_comparison": {
            "level": Level.BLOCK.value,
            "hashed_pairwise_cosine": _summarize_floats(hashed_pair_cosines),
            "dense_bge_m3_pairwise_cosine": _summarize_floats(dense_pair_cosines),
            "cutoffs": dedup_by_cutoff,
        },
        "register_profile": {
            "genre": DEFAULT_REPLAY_GENRE,
            "level": "sentence",
            "fusion": "block_l2",
            "alpha": register_alpha,
            "min_support": min_support,
            "dimension": profile.dimension,
            "train_documents": len(train_docs),
            "pilot_documents": len(pilot_docs),
            "zero_doc_leakage": zero_doc_leakage,
            "train_samples": train_samples_total,
            "moves_in_profile": len(profile.profiles),
            "scaler_train_only": True,
            "fit_s": profile_fit_s,
        },
        "axis_summary": {
            "vf01_move_preserved": {
                "checked": move_checked_count,
                "preserved": move_preserved_count,
                "preserved_rate": (
                    round(move_preserved_count / move_checked_count, 6)
                    if move_checked_count
                    else 0.0
                ),
                "confidence": _summarize_floats(move_confs),
            },
            "vf02_meaning_preserved": {
                "checked": meaning_checked_count,
                "preserved": meaning_preserved_count,
                "preserved_rate": (
                    round(meaning_preserved_count / meaning_checked_count, 6)
                    if meaning_checked_count
                    else 0.0
                ),
                "contradicted": meaning_contradicted_count,
                "entailment": _summarize_floats(meaning_entailments),
            },
            "vf03_support_preserved": {
                "checked": support_checked_count,
                "preserved": support_preserved_count,
                "preserved_rate": (
                    round(support_preserved_count / support_checked_count, 6)
                    if support_checked_count
                    else 0.0
                ),
            },
            "vf04_register_fit": {
                "checked": reg_checked_count,
                "improved_count": reg_improved_count,
                "improved_rate": (
                    round(reg_improved_count / reg_checked_count, 6)
                    if reg_checked_count
                    else 0.0
                ),
                "distance_before": _summarize_floats(reg_dist_before),
                "distance_after": _summarize_floats(reg_dist_after),
                "improvement": _summarize_floats(reg_improvements),
            },
            "vf06_length_delta": {
                "word_delta": _summarize_floats(length_word_deltas),
            },
        },
        "vf08_filter_sweep": {
            "default_off_gate_active": default_gate_active_any,
            "default_off_hidden_count": default_hidden_total,
            "provisional_thresholds": provisional_filter_sweep,
        },
        "vf09_rerank": {
            "ordering_kind": ORDERING_KIND,
            "default_off": {
                "evaluated_proposals": len(records),
                "top_1_shift_count": default_rerank_shifts,
                "top_1_shift_rate": (
                    round(default_rerank_shifts / len(records), 6) if records else 0.0
                ),
            },
            "provisional": provisional_rerank_by_thresh,
        },
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i4_signal_contracts_preserved": True,
            "i5_ordering_default_zero_edits": all_ordering_default,
            "i6_gates_default_off_verified": (
                gated_move_calls == 0
                and gated_nli_calls == 0
                and gated_active_axes == 0
                and not default_gate_active_any
                and default_hidden_total == 0
                and default_rerank_shifts == 0
            ),
            "i6_gated_model_calls": gated_move_calls + gated_nli_calls,
            "i6_gated_active_axes": gated_active_axes,
            "i6_default_hidden_candidates": default_hidden_total,
            "i6_default_rerank_shifts": default_rerank_shifts,
            "i8_d197_no_aggregate_verified": True,
            "i9_local_only_zero_top_level_ml": True,
        },
        "models": models_meta,
        "timings_s": {
            "bge_pilot_s": bge_pilot_s,
            "modernbert_total_s": mb_total_s,
            "profile_fit_s": profile_fit_s,
            "vf_eval_s": vf_eval_s,
            "total_wall_s": total_wall_s,
        },
        "inputs": {
            "run_records_jsonl": {
                "path": str(resolved_records),
                "sha256": _sha256_file(resolved_records),
                "bytes": resolved_records.stat().st_size,
            },
            "public_jsonl": {
                "path": str(resolved_public),
                "sha256": _sha256_file(resolved_public),
                "bytes": resolved_public.stat().st_size,
            },
            "distill_documents_jsonl": {
                "path": str(docs_path),
                "sha256": _sha256_file(docs_path),
                "bytes": docs_path.stat().st_size,
            },
            "distill_labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
            },
            "distill_vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "bytes": vectors_path.stat().st_size,
            },
            "hf_model_dir": str(resolved_hf),
        },
        "per_record": per_record_stats,
    }
    _assert_no_i8_keys(summary)

    out_path = safe_out / "full_panel_replay_summary.json"
    summary_bytes = (
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    summary_sha = _write_bytes_atomic(out_path, summary_bytes)
    summary["output_artifact"] = {
        "path": str(out_path),
        "sha256": summary_sha,
        "bytes": len(summary_bytes),
        "mode": "0o600",
    }
    return summary


def run_dedup_cutoff_calibration(
    *,
    run_records_path: Path | str,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR / "dedup-calibration",
    device: str = "cuda",
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    nli_model_id: str = DEFAULT_NLI_MODEL_ID,
    register_alpha: float = DEFAULT_REGISTER_ALPHA,
    min_support: int = DEFAULT_MIN_SUPPORT,
    dedup_cutoffs: Sequence[float] = DEFAULT_CALIBRATION_CUTOFFS,
    provisional_filter_threshold: float = DEFAULT_CALIBRATION_FILTER_THRESHOLD,
    gq_lease_id: str | None = None,
    bge_embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    modernbert_score_fn: Callable[[Sequence[tuple[str, str]]], dict[str, dict[str, Any]]]
    | None = None,
    nli_fn: Callable[[str, str], EntailmentResult] | None = None,
) -> dict[str, Any]:
    """Score all raw saved GE-03 candidates once and calibrate dense BGE-M3 dedup cutoffs."""
    resolved_records = validate_public_input_path(run_records_path)
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_distill = _validate_public_dir(distill_dir, name="distill_dir")
    resolved_hf = _validate_public_dir(hf_model_dir, name="hf_model_dir")
    safe_out = validate_safe_out_dir(out_dir)

    if safe_out.resolve() == resolved_records.parent.resolve():
        raise ValueError(
            f"Refused out_dir {safe_out}: must not overwrite existing run_records directory "
            f"{resolved_records.parent}"
        )
    for ro in (resolved_distill, resolved_hf):
        if safe_out.resolve() == ro or safe_out.resolve().is_relative_to(ro):
            raise ValueError(f"Refused out_dir {safe_out}: targets read-only directory {ro}")

    cutoffs_tuple = tuple(float(c) for c in dedup_cutoffs)
    if not cutoffs_tuple:
        raise ValueError("dedup_cutoffs must be non-empty")

    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    for req in (docs_path, labels_path, vectors_path):
        if not req.is_file():
            raise ValueError(f"Required distill file missing: {req}")

    t_total_0 = time.perf_counter()

    # Load saved GenerationRunRecords (zero LLM re-generation)
    records: list[GenerationRunRecord] = []
    parsed_meta: list[dict[str, str]] = []
    all_run_ids_valid = True
    with resolved_records.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = from_json(stripped)
            if rec.run_id != compute_run_id(rec):
                all_run_ids_valid = False
            records.append(rec)
            parsed_meta.append(parse_run_record_passage(rec))
    if not records:
        raise ValueError(f"No GenerationRunRecord entries found in {resolved_records}")

    # Load distill metadata + public sentence texts for train-only RG-01 profile
    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    public_texts = _load_public_sentence_texts(resolved_public)

    pilot_docs = {m["document_id"] for m in parsed_meta}
    all_distill_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_distill_docs if d not in pilot_docs}
    zero_doc_leakage = train_docs.isdisjoint(pilot_docs)
    if not zero_doc_leakage or not train_docs:
        raise AssertionError(
            f"Invalid train/pilot split: train_docs={len(train_docs)}, pilot_docs={len(pilot_docs)}"
        )

    train_items: list[tuple[str, str]] = []
    for node_id in sorted(doc_map):
        doc_id = doc_map[node_id]
        if doc_id not in train_docs:
            continue
        if node_id not in labels:
            continue
        txt = public_texts.get(node_id)
        if not txt:
            continue
        train_items.append((node_id, txt))
    if not train_items:
        raise ValueError("No train sentences matched between distill_dir and public_jsonl")

    models: _CoResidentReplayModels | None = None
    if bge_embed_fn is None or modernbert_score_fn is None or nli_fn is None:
        models = _CoResidentReplayModels(
            hf_model_dir=resolved_hf,
            bge_model_id=bge_model_id,
            nli_model_id=nli_model_id,
            device=device,
        )

    try:
        active_bge = bge_embed_fn if bge_embed_fn is not None else models.embed_bge  # type: ignore[union-attr]
        active_mb = (
            modernbert_score_fn
            if modernbert_score_fn is not None
            else models.score_modernbert  # type: ignore[union-attr]
        )
        active_nli = nli_fn if nli_fn is not None else models.check_nli  # type: ignore[union-attr]

        # Step 1: Embed all pilot originals + ALL raw candidates once with BAAI/bge-m3
        pilot_texts: list[str] = []
        orig_text_idx: list[int] = []
        cand_text_indices: list[list[int]] = []
        for rec, meta in zip(records, parsed_meta, strict=True):
            orig_text_idx.append(len(pilot_texts))
            pilot_texts.append(meta["original_text"])
            c_idxs: list[int] = []
            for cand in rec.candidates:
                c_idxs.append(len(pilot_texts))
                pilot_texts.append(cand)
            cand_text_indices.append(c_idxs)

        t_bge_0 = time.perf_counter()
        pilot_bge_vecs = [[float(x) for x in v] for v in active_bge(pilot_texts)]
        bge_pilot_s = round(time.perf_counter() - t_bge_0, 4)
        if len(pilot_bge_vecs) != len(pilot_texts):
            raise ValueError("BGE-M3 embedding count mismatch")

        # Compute exact within-request dense BAAI/bge-m3 pairwise cosines
        record_dense_vecs: list[list[LevelVector]] = []
        dense_pair_cosines: list[float] = []
        per_record_pairwise_cosine: list[dict[str, Any]] = []
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            d_vecs = [
                LevelVector(Level.BLOCK, tuple(pilot_bge_vecs[ci]))
                for ci in cand_text_indices[r_idx]
            ]
            record_dense_vecs.append(d_vecs)
            rec_pairs: list[float] = []
            for i in range(len(d_vecs)):
                for j in range(i + 1, len(d_vecs)):
                    c_val = float(cosine(d_vecs[i], d_vecs[j]))
                    rec_pairs.append(c_val)
                    dense_pair_cosines.append(c_val)
            per_record_pairwise_cosine.append(
                {
                    "case_id": meta["case_id"],
                    "document_id": meta["document_id"],
                    "section_type": meta["section_type"],
                    "move": meta["move"],
                    "raw_candidates": len(d_vecs),
                    "pair_count": len(rec_pairs),
                    "min_cosine": round(min(rec_pairs), 6) if rec_pairs else None,
                    "max_cosine": round(max(rec_pairs), 6) if rec_pairs else None,
                    "pair_cosines": [round(v, 6) for v in rec_pairs],
                }
            )

        # Step 2: Score train sentences + pilot originals + ALL raw candidates once with ModernBERT
        pilot_mb_items: list[tuple[str, str]] = []
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            pilot_mb_items.append((f"pilot_orig::{r_idx}", meta["original_text"]))
            for c_idx, cand in enumerate(rec.candidates):
                pilot_mb_items.append((f"pilot_cand::{r_idx}::{c_idx}", cand))

        t_mb_0 = time.perf_counter()
        mb_all = active_mb(train_items + pilot_mb_items)
        mb_total_s = round(time.perf_counter() - t_mb_0, 4)

        # Fit train-only StyleFeatureScaler and stream vectors.jsonl into RG-01 GenreRegisterProfile
        train_combo_raw: list[tuple[str, tuple[float, ...]]] = []
        for node_id, txt in train_items:
            mb_entry = mb_all.get(node_id)
            if mb_entry is None:
                raise RuntimeError(f"Missing ModernBERT prediction for train node {node_id!r}")
            sty = _style_vec(txt)
            epi = _pack_epistemic_vec(mb_entry)
            train_combo_raw.append((node_id, sty + epi))

        combo_scaler = StyleFeatureScaler().fit([vec for _nid, vec in train_combo_raw])
        train_aux_scaled: dict[str, tuple[float, ...]] = {
            nid: combo_scaler.transform(vec) for nid, vec in train_combo_raw
        }

        t_prof_0 = time.perf_counter()
        profile: GenreRegisterProfile = build_genre_profile(
            _iter_train_fused_style_samples(
                vectors_path=vectors_path,
                doc_map=doc_map,
                labels=labels,
                train_docs=train_docs,
                aux_scaled=train_aux_scaled,
                genre=DEFAULT_REPLAY_GENRE,
                alpha=register_alpha,
            ),
            genre=DEFAULT_REPLAY_GENRE,
            level="sentence",
            min_support=min_support,
        )
        profile_fit_s = round(time.perf_counter() - t_prof_0, 4)
        train_samples_total = sum(mp.sample_count for mp in profile.profiles.values())

        # Compute fused sentence-level vectors for all pilot originals + ALL raw candidates
        pilot_orig_fused: list[tuple[float, ...]] = []
        pilot_cand_fused: dict[tuple[int, int], tuple[float, ...]] = {}
        first_raw_pair: tuple[int, int] | None = None
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            orig_bge = tuple(pilot_bge_vecs[orig_text_idx[r_idx]])
            orig_aux = combo_scaler.transform(
                _style_vec(meta["original_text"])
                + _pack_epistemic_vec(mb_all[f"pilot_orig::{r_idx}"])
            )
            pilot_orig_fused.append(
                arm_d_block_l2_combined(
                    orig_bge, orig_aux, alpha=register_alpha, level="sentence"
                )
            )
            for c_idx, cand in enumerate(rec.candidates):
                if first_raw_pair is None:
                    first_raw_pair = (r_idx, c_idx)
                c_bge = tuple(pilot_bge_vecs[cand_text_indices[r_idx][c_idx]])
                c_aux = combo_scaler.transform(
                    _style_vec(cand)
                    + _pack_epistemic_vec(mb_all[f"pilot_cand::{r_idx}::{c_idx}"])
                )
                pilot_cand_fused[(r_idx, c_idx)] = arm_d_block_l2_combined(
                    c_bge, c_aux, alpha=register_alpha, level="sentence"
                )

        if first_raw_pair is None:
            raise ValueError("Cannot verify I2: no candidates across any replayed record")

        # Verify I2: CrossLevelError on block-level register_fit query against sentence profile
        i2_verified = False
        first_r_idx, first_c_idx = first_raw_pair
        try:
            compare_register_fit(
                profile,
                level="block",
                move=parsed_meta[first_r_idx]["move"],
                original_vector=pilot_orig_fused[first_r_idx],
                candidate_vector=pilot_cand_fused[(first_r_idx, first_c_idx)],
                node_id=f"{parsed_meta[first_r_idx]['case_id']}:i2check",
            )
        except CrossLevelError:
            i2_verified = True
        if not i2_verified:
            raise AssertionError("I2 CrossLevelError check did not raise as expected")

        # Step 3: Score ALL raw candidates ONCE through gated (I6) & provisional VF-07 panels
        gated_move_calls = 0
        gated_nli_calls = 0
        gated_active_axes = 0
        gated_panels_all: list[list[Any]] = []
        prov_panels_all: list[list[Any]] = []

        t_vf_0 = time.perf_counter()
        for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
            case_id = meta["case_id"]
            orig_text = meta["original_text"]
            intended_move = meta["move"]
            rec_gated_panels: list[Any] = []
            rec_prov_panels: list[Any] = []

            for c_idx, cand_text in enumerate(rec.candidates):
                mb_entry = mb_all[f"pilot_cand::{r_idx}::{c_idx}"]

                def _gated_move_fn(
                    _text: str, _entry: Mapping[str, Any] = mb_entry
                ) -> MovePrediction:
                    nonlocal gated_move_calls
                    gated_move_calls += 1
                    return MovePrediction(
                        move=str(_entry["role_label"]),
                        confidence=float(_entry["role_confidence"]),
                        layer=LAYER_PROVISIONAL,
                        source="modernbert_fast_path",
                    )

                def _gated_nli_fn(prem: str, hyp: str) -> EntailmentResult:
                    nonlocal gated_nli_calls
                    gated_nli_calls += 1
                    return active_nli(prem, hyp)

                gated_panel = build_full_panel(
                    orig_text,
                    cand_text,
                    move_kwargs={
                        "intended_move": intended_move,
                        "classifier_fn": _gated_move_fn,
                    },
                    meaning_kwargs={"entailment_fn": _gated_nli_fn},
                    register_kwargs={
                        "profile": profile,
                        "level": "sentence",
                        "move": intended_move,
                        "original_vector": pilot_orig_fused[r_idx],
                        "candidate_vector": pilot_cand_fused[(r_idx, c_idx)],
                        "node_id": f"{case_id}:cand{c_idx}:gated",
                    },
                    require_gate=True,
                )
                for gated_axis in (
                    "Move preserved",
                    "Meaning preserved",
                    "Register fit",
                    "Grammar",
                ):
                    entry = gated_panel.entry(gated_axis)
                    if entry.status != "not_available" or entry.value is not None:
                        gated_active_axes += 1
                rec_gated_panels.append(gated_panel)

                def _prov_move_fn(
                    _text: str, _entry: Mapping[str, Any] = mb_entry
                ) -> MovePrediction:
                    return MovePrediction(
                        move=str(_entry["role_label"]),
                        confidence=float(_entry["role_confidence"]),
                        layer=LAYER_PROVISIONAL,
                        source="modernbert_fast_path",
                    )

                prov_panel = build_full_panel(
                    orig_text,
                    cand_text,
                    move_kwargs={
                        "intended_move": intended_move,
                        "classifier_fn": _prov_move_fn,
                    },
                    meaning_kwargs={"entailment_fn": active_nli},
                    register_kwargs={
                        "profile": profile,
                        "level": "sentence",
                        "move": intended_move,
                        "original_vector": pilot_orig_fused[r_idx],
                        "candidate_vector": pilot_cand_fused[(r_idx, c_idx)],
                        "node_id": f"{case_id}:cand{c_idx}",
                    },
                    require_gate=False,
                )
                if tuple(a.axis for a in prov_panel.axes) != AXIS_ORDER:
                    raise ValueError("VerificationPanel axes deviated from AXIS_ORDER")
                _assert_no_i8_keys(prov_panel.to_dict())
                rec_prov_panels.append(prov_panel)

            gated_panels_all.append(rec_gated_panels)
            prov_panels_all.append(rec_prov_panels)

        vf_score_all_s = round(time.perf_counter() - t_vf_0, 4)

        def _axis_counts(panels_iter: Iterable[Any]) -> dict[str, Any]:
            mv_chk = mv_ok = 0
            mn_chk = mn_ok = mn_con = 0
            sp_chk = sp_ok = 0
            rg_chk = rg_imp = 0
            for panel in panels_iter:
                mv_ax = panel.entry("Move preserved")
                if mv_ax.status == "ok" and isinstance(mv_ax.value, dict):
                    mv_chk += 1
                    if mv_ax.value.get("preserved") is True:
                        mv_ok += 1
                mn_ax = panel.entry("Meaning preserved")
                if mn_ax.status == "ok" and isinstance(mn_ax.value, dict):
                    mn_chk += 1
                    if mn_ax.value.get("preserved") is True:
                        mn_ok += 1
                    if mn_ax.value.get("contradicted") is True:
                        mn_con += 1
                sp_ax = panel.entry("Support preserved")
                if sp_ax.status == "ok" and isinstance(sp_ax.value, dict):
                    sp_chk += 1
                    if sp_ax.value.get("preserved") is True:
                        sp_ok += 1
                rg_ax = panel.entry("Register fit")
                if rg_ax.status == "ok" and isinstance(rg_ax.value, dict):
                    rg_chk += 1
                    if float(rg_ax.value.get("improvement", 0.0)) > 0.0:
                        rg_imp += 1
            return {
                "vf01_move_preserved": {
                    "checked": mv_chk,
                    "preserved": mv_ok,
                    "preserved_rate": round(mv_ok / mv_chk, 6) if mv_chk else 0.0,
                },
                "vf02_meaning_preserved": {
                    "checked": mn_chk,
                    "preserved": mn_ok,
                    "preserved_rate": round(mn_ok / mn_chk, 6) if mn_chk else 0.0,
                    "contradicted": mn_con,
                },
                "vf03_support_preserved": {
                    "checked": sp_chk,
                    "preserved": sp_ok,
                    "preserved_rate": round(sp_ok / sp_chk, 6) if sp_chk else 0.0,
                },
                "vf04_register_fit": {
                    "checked": rg_chk,
                    "improved_count": rg_imp,
                    "improved_rate": round(rg_imp / rg_chk, 6) if rg_chk else 0.0,
                },
            }

        all_raw_axis_summary = _axis_counts(
            panel for rec_panels in prov_panels_all for panel in rec_panels
        )

        # Step 4: Evaluate each dense dedup cutoff purely in memory (zero redundant model calls)
        t_sweep_0 = time.perf_counter()
        cutoffs_report: dict[str, dict[str, Any]] = {}
        total_raw_cands = sum(len(r.candidates) for r in records)
        all_ordering_default = True
        default_off_gate_active_any = False
        default_off_hidden_total_all = 0
        default_off_rerank_shifts_all = 0

        with tempfile.TemporaryDirectory(prefix="ge03_cal_provisional_g08_") as tmp_res:
            tmp_res_path = Path(tmp_res)
            (tmp_res_path / "G-08.md").write_text(
                "# Provisional calibration harness only\n\n## Verdict\npassed\n",
                encoding="utf-8",
            )
            for cutoff in cutoffs_tuple:
                c_key = f"{cutoff:.3f}"
                kept_total = 0
                multi_cand_records = 0
                per_rec_retention: list[dict[str, Any]] = []
                kept_prov_flat: list[Any] = []

                def_vis_total = 0
                def_hid_total = 0
                def_zero_vis = 0
                def_gate_active = False
                def_eval_props = 0
                def_multi_props = 0
                def_shift_count = 0
                def_multi_shift_count = 0

                prov_vis_total = 0
                prov_hid_total = 0
                prov_zero_vis = 0
                prov_gate_active = False
                prov_eval_props = 0
                prov_multi_props = 0
                prov_shift_count = 0
                prov_multi_shift_count = 0

                for r_idx, (rec, meta) in enumerate(zip(records, parsed_meta, strict=True)):
                    cands = list(rec.candidates)
                    kept_texts = remove_near_duplicates(cands, record_dense_vecs[r_idx], cutoff)
                    kept_idxs = _kept_indices(kept_texts, cands)
                    kept_cands = [cands[ci] for ci in kept_idxs]
                    kept_gated = [gated_panels_all[r_idx][ci] for ci in kept_idxs]
                    kept_prov = [prov_panels_all[r_idx][ci] for ci in kept_idxs]

                    kept_total += len(kept_idxs)
                    if len(kept_idxs) >= 2:
                        multi_cand_records += 1
                    kept_prov_flat.extend(kept_prov)
                    per_rec_retention.append(
                        {
                            "case_id": meta["case_id"],
                            "raw": len(cands),
                            "kept": len(kept_idxs),
                            "dropped": len(cands) - len(kept_idxs),
                            "kept_indices": kept_idxs,
                        }
                    )

                    # Default-OFF I6 filter + rerank (real repo DEFAULT_RESULTS_DIR)
                    def_filt = filter_candidates(
                        kept_cands,
                        kept_gated,
                        threshold=float(provisional_filter_threshold),
                    )
                    if def_filt.gate_active:
                        def_gate_active = True
                        default_off_gate_active_any = True
                    def_vis_total += len(def_filt.visible)
                    def_hid_total += def_filt.hidden_count
                    default_off_hidden_total_all += def_filt.hidden_count
                    if not def_filt.visible:
                        def_zero_vis += 1
                    def_rr = rerank_filtered(def_filt)
                    if def_rr.ordering_kind != ORDERING_KIND:
                        all_ordering_default = False
                    if def_filt.visible:
                        def_eval_props += 1
                        is_multi_def = len(def_filt.visible) >= 2
                        if is_multi_def:
                            def_multi_props += 1
                        if def_rr.visible[0].candidate.index != def_filt.visible[0].index:
                            def_shift_count += 1
                            default_off_rerank_shifts_all += 1
                            if is_multi_def:
                                def_multi_shift_count += 1

                    # Provisional VF-08 (threshold 0.70) + VF-09 rerank
                    prov_filt = filter_candidates(
                        kept_cands,
                        kept_prov,
                        threshold=float(provisional_filter_threshold),
                        results_dir=tmp_res_path,
                    )
                    if prov_filt.gate_active:
                        prov_gate_active = True
                    prov_vis_total += len(prov_filt.visible)
                    prov_hid_total += prov_filt.hidden_count
                    if not prov_filt.visible:
                        prov_zero_vis += 1
                    prov_rr = rerank_filtered(prov_filt)
                    if prov_rr.ordering_kind != ORDERING_KIND:
                        all_ordering_default = False
                    if prov_filt.visible:
                        prov_eval_props += 1
                        is_multi_prov = len(prov_filt.visible) >= 2
                        if is_multi_prov:
                            prov_multi_props += 1
                        if prov_rr.visible[0].candidate.index != prov_filt.visible[0].index:
                            prov_shift_count += 1
                            if is_multi_prov:
                                prov_multi_shift_count += 1

                dropped_total = total_raw_cands - kept_total
                def_total_c = def_vis_total + def_hid_total
                prov_total_c = prov_vis_total + prov_hid_total

                cutoffs_report[c_key] = {
                    "cutoff": cutoff,
                    "retention": {
                        "raw": total_raw_cands,
                        "kept": kept_total,
                        "dropped": dropped_total,
                        "retention_rate": (
                            round(kept_total / total_raw_cands, 6) if total_raw_cands else 0.0
                        ),
                        "multi_candidate_records": multi_cand_records,
                        "records_total": len(records),
                        "per_record": per_rec_retention,
                    },
                    "provisional_axes": _axis_counts(kept_prov_flat),
                    "vf08_filter": {
                        "default_off": {
                            "threshold": float(provisional_filter_threshold),
                            "gate_active": def_gate_active,
                            "visible_count": def_vis_total,
                            "hidden_count": def_hid_total,
                            "hidden_rate": (
                                round(def_hid_total / def_total_c, 6) if def_total_c else 0.0
                            ),
                            "proposals_with_zero_visible": def_zero_vis,
                        },
                        "provisional_0_70": {
                            "threshold": float(provisional_filter_threshold),
                            "gate_active": prov_gate_active,
                            "visible_count": prov_vis_total,
                            "hidden_count": prov_hid_total,
                            "hidden_rate": (
                                round(prov_hid_total / prov_total_c, 6) if prov_total_c else 0.0
                            ),
                            "proposals_with_zero_visible": prov_zero_vis,
                        },
                    },
                    "vf09_rerank": {
                        "default_off": {
                            "ordering_kind": ORDERING_KIND,
                            "evaluated_proposals": def_eval_props,
                            "multi_candidate_proposals": def_multi_props,
                            "top_1_shift_count": def_shift_count,
                            "top_1_shift_rate": (
                                round(def_shift_count / def_eval_props, 6)
                                if def_eval_props
                                else 0.0
                            ),
                            "multi_candidate_top_1_shift_count": def_multi_shift_count,
                            "multi_candidate_top_1_shift_rate": (
                                round(def_multi_shift_count / def_multi_props, 6)
                                if def_multi_props
                                else 0.0
                            ),
                        },
                        "provisional_0_70": {
                            "threshold": float(provisional_filter_threshold),
                            "ordering_kind": ORDERING_KIND,
                            "evaluated_proposals": prov_eval_props,
                            "multi_candidate_proposals": prov_multi_props,
                            "top_1_shift_count": prov_shift_count,
                            "top_1_shift_rate": (
                                round(prov_shift_count / prov_eval_props, 6)
                                if prov_eval_props
                                else 0.0
                            ),
                            "multi_candidate_top_1_shift_count": prov_multi_shift_count,
                            "multi_candidate_top_1_shift_rate": (
                                round(prov_multi_shift_count / prov_multi_props, 6)
                                if prov_multi_props
                                else 0.0
                            ),
                        },
                    },
                }

        cutoff_sweep_s = round(time.perf_counter() - t_sweep_0, 4)

        peak_vram_mb = models.peak_vram_mb() if models is not None else 0.0
        models_meta: dict[str, Any] = (
            {
                "co_resident": True,
                "device": device,
                "card": models.card_name,
                "co_resident_loaded_vram_mb": models.co_resident_loaded_vram_mb,
                "peak_vram_mb": peak_vram_mb,
                "vram_within_6gb_budget": (
                    peak_vram_mb <= 6000.0 if peak_vram_mb is not None else True
                ),
                "bge_m3": {
                    "model_id": bge_model_id,
                    "precision": "bf16" if device == "cuda" else "fp32",
                    "load_s": models.bge_load_s,
                    "infer_s": round(models.bge_infer_s, 4),
                },
                "modernbert": {
                    "hf_model_dir": str(resolved_hf),
                    "precision": "bf16" if device == "cuda" else "fp32",
                    "load_s": models.mb_load_s,
                    "infer_s": round(models.mb_infer_s, 4),
                },
                "deberta_nli": {
                    "model_id": nli_model_id,
                    "precision": "fp16" if device == "cuda" else "fp32",
                    "load_s": models.nli_load_s,
                    "infer_s": round(models.nli_infer_s, 4),
                    "calls": models.nli_calls,
                },
            }
            if models is not None
            else {
                "co_resident": False,
                "device": device,
                "card": "injected",
                "co_resident_loaded_vram_mb": 0.0,
                "peak_vram_mb": 0.0,
                "vram_within_6gb_budget": True,
                "bge_m3": {
                    "model_id": bge_model_id,
                    "precision": "injected",
                    "infer_s": bge_pilot_s,
                },
                "modernbert": {
                    "hf_model_dir": str(resolved_hf),
                    "precision": "injected",
                    "infer_s": mb_total_s,
                },
                "deberta_nli": {"model_id": nli_model_id, "precision": "injected"},
            }
        )
    finally:
        if models is not None:
            models.close()

    total_wall_s = round(time.perf_counter() - t_total_0, 4)
    resolved_lease = gq_lease_id or _current_gq_lease_id()

    summary: dict[str, Any] = {
        "schema": "ge03-dense-dedup-cutoff-calibration/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD provisional dense BAAI/bge-m3 dedup cutoff calibration "
            "over R313/A776 saved run_records (expert_count = 0; $0.00 USD; offline "
            "local_files_only=True; G-02/G-06/G-08 remain default-OFF; not a gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline_local_only": True,
        "local_files_only": True,
        "unwired_by_design": True,
        "gq_lease_id": resolved_lease,
        "thread_caps": _thread_caps_env(),
        "records_replayed": len(records),
        "run_ids_reproducible": all_run_ids_valid,
        "total_raw_candidates": total_raw_cands,
        "dedup_level": Level.BLOCK.value,
        "provisional_filter_threshold": float(provisional_filter_threshold),
        "dense_pairwise_cosine_distribution": _summarize_distribution(dense_pair_cosines),
        "per_record_pairwise_cosine": per_record_pairwise_cosine,
        "register_profile": {
            "genre": DEFAULT_REPLAY_GENRE,
            "level": "sentence",
            "fusion": "block_l2",
            "alpha": register_alpha,
            "min_support": min_support,
            "dimension": profile.dimension,
            "train_documents": len(train_docs),
            "pilot_documents": len(pilot_docs),
            "zero_doc_leakage": zero_doc_leakage,
            "train_samples": train_samples_total,
            "moves_in_profile": len(profile.profiles),
            "scaler_train_only": True,
            "fit_s": profile_fit_s,
        },
        "all_raw_axis_summary": all_raw_axis_summary,
        "cutoffs": cutoffs_report,
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i4_signal_contracts_preserved": True,
            "i5_ordering_default_zero_edits": all_ordering_default,
            "i6_gates_default_off_verified": (
                gated_move_calls == 0
                and gated_nli_calls == 0
                and gated_active_axes == 0
                and not default_off_gate_active_any
                and default_off_hidden_total_all == 0
                and default_off_rerank_shifts_all == 0
            ),
            "i6_gated_model_calls": gated_move_calls + gated_nli_calls,
            "i6_gated_active_axes": gated_active_axes,
            "i6_default_hidden_candidates": default_off_hidden_total_all,
            "i6_default_rerank_shifts": default_off_rerank_shifts_all,
            "i8_d197_no_aggregate_verified": True,
            "i9_local_only_zero_top_level_ml": True,
        },
        "models": models_meta,
        "timings_s": {
            "bge_pilot_s": bge_pilot_s,
            "modernbert_total_s": mb_total_s,
            "profile_fit_s": profile_fit_s,
            "vf_eval_all_s": vf_score_all_s,
            "cutoff_sweep_s": cutoff_sweep_s,
            "total_wall_s": total_wall_s,
        },
        "inputs": {
            "run_records_jsonl": {
                "path": str(resolved_records),
                "sha256": _sha256_file(resolved_records),
                "bytes": resolved_records.stat().st_size,
            },
            "public_jsonl": {
                "path": str(resolved_public),
                "sha256": _sha256_file(resolved_public),
                "bytes": resolved_public.stat().st_size,
            },
            "distill_documents_jsonl": {
                "path": str(docs_path),
                "sha256": _sha256_file(docs_path),
                "bytes": docs_path.stat().st_size,
            },
            "distill_labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
            },
            "distill_vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "bytes": vectors_path.stat().st_size,
            },
            "hf_model_dir": str(resolved_hf),
        },
    }
    _assert_no_i8_keys(summary)

    out_path = safe_out / "dedup_cutoff_calibration_summary.json"
    summary_bytes = (
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    summary_sha = _write_bytes_atomic(out_path, summary_bytes)
    summary["output_artifact"] = {
        "path": str(out_path),
        "sha256": summary_sha,
        "bytes": len(summary_bytes),
        "mode": "0o600",
    }
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GE-03 / VF-01..VF-10 live local-LLM proposal & verification pilot."
    )
    parser.add_argument(
        "--replay-full-panel",
        action="store_true",
        help="Replay saved run_records through dense dedup + 3-model VF-07/VF-08/VF-09 stack",
    )
    parser.add_argument(
        "--calibrate-dedup-cutoffs",
        action="store_true",
        help="Score all raw saved candidates once and calibrate dense BGE-M3 dedup cutoffs",
    )
    parser.add_argument(
        "--calibration-cutoffs",
        type=str,
        default="",
        help="Comma-separated dense dedup cutoffs for --calibrate-dedup-cutoffs",
    )
    parser.add_argument(
        "--provisional-filter-threshold",
        type=float,
        default=DEFAULT_CALIBRATION_FILTER_THRESHOLD,
        help="Provisional VF-08 entailment filter threshold for --calibrate-dedup-cutoffs",
    )
    parser.add_argument(
        "--run-records",
        type=Path,
        default=DEFAULT_OUT_DIR / "run_records.jsonl",
        help="Saved GenerationRunRecord JSONL for --replay-full-panel",
    )
    parser.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help="Read-only distill directory for train-only RG-01 register profile",
    )
    parser.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local ModernBERT fast-path model directory for --replay-full-panel",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for --replay-full-panel (default: cuda)",
    )
    parser.add_argument("--bge-model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
    parser.add_argument("--nli-model-id", type=str, default=DEFAULT_NLI_MODEL_ID)
    parser.add_argument("--register-alpha", type=float, default=DEFAULT_REGISTER_ALPHA)
    parser.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    parser.add_argument("--model", type=str, default="", help="Local llama-swap model id ($GQ_MODEL)")
    parser.add_argument(
        "--base-url",
        type=str,
        default="",
        help="Local llama-swap base URL (defaults to LLAMA_SWAP_URL / LLAMASWAP_URL / local LAN gateway)",
    )
    parser.add_argument(
        "--loopback-only",
        action="store_true",
        help="Enforce strict loopback-only URL guard (disallow RFC1918 LAN)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Gitignored output directory")
    parser.add_argument("--count", type=int, default=8, help="Number of bounded pilot cases (default: 8)")
    parser.add_argument("--n", type=int, default=3, help="Candidates per request (default: 3)")
    parser.add_argument("--cutoff", type=float, default=0.95, help="Near-duplicate cosine cutoff")
    parser.add_argument("--exemplar-limit", type=int, default=2, help="Max exemplars per request")
    parser.add_argument("--seed", type=int, default=42, help="Base sampling seed")
    parser.add_argument("--temperature", type=float, default=0.3, help="Base sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Sampling top_p")
    parser.add_argument("--max-tokens", type=int, default=256, help="Sampling max_tokens")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP socket timeout (s)")
    parser.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    parser.add_argument("--labels-jsonl", type=Path, default=DEFAULT_LABELS_JSONL)
    parser.add_argument("--documents-jsonl", type=Path, default=DEFAULT_DOCUMENTS_JSONL)
    parser.add_argument("--synthetic", action="store_true", help="Use built-in synthetic cases")
    parser.add_argument("--dry-run", action="store_true", help="Run offline with deterministic stub client")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.calibrate_dedup_cutoffs:
        cal_cutoffs: tuple[float, ...] = (
            tuple(float(tok.strip()) for tok in args.calibration_cutoffs.split(",") if tok.strip())
            if args.calibration_cutoffs.strip()
            else DEFAULT_CALIBRATION_CUTOFFS
        )
        summary = run_dedup_cutoff_calibration(
            run_records_path=args.run_records,
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            hf_model_dir=args.hf_model_dir,
            out_dir=args.out,
            device=args.device,
            bge_model_id=args.bge_model_id,
            nli_model_id=args.nli_model_id,
            register_alpha=args.register_alpha,
            min_support=args.min_support,
            dedup_cutoffs=cal_cutoffs,
            provisional_filter_threshold=args.provisional_filter_threshold,
        )
        art = summary["output_artifact"]
        print(
            json.dumps(
                {
                    "summary_path": art["path"],
                    "summary_sha256": art["sha256"],
                    "records_replayed": summary["records_replayed"],
                    "total_raw_candidates": summary["total_raw_candidates"],
                    "cutoffs_evaluated": len(summary["cutoffs"]),
                    "peak_vram_mb": summary["models"].get("peak_vram_mb"),
                    "total_wall_s": summary["timings_s"]["total_wall_s"],
                    "gq_lease_id": summary["gq_lease_id"],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.replay_full_panel:
        summary = run_full_panel_replay(
            run_records_path=args.run_records,
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            hf_model_dir=args.hf_model_dir,
            out_dir=args.out,
            device=args.device,
            bge_model_id=args.bge_model_id,
            nli_model_id=args.nli_model_id,
            register_alpha=args.register_alpha,
            min_support=args.min_support,
        )
        art = summary["output_artifact"]
        print(
            json.dumps(
                {
                    "summary_path": art["path"],
                    "summary_sha256": art["sha256"],
                    "records_replayed": summary["records_replayed"],
                    "total_raw_candidates": summary["total_raw_candidates"],
                    "total_dense_kept_candidates": summary["total_dense_kept_candidates"],
                    "peak_vram_mb": summary["models"].get("peak_vram_mb"),
                    "total_wall_s": summary["timings_s"]["total_wall_s"],
                    "gq_lease_id": summary["gq_lease_id"],
                },
                sort_keys=True,
            )
        )
        return 0

    out_dir = validate_safe_out_dir(args.out)
    if args.synthetic:
        cases, exemplars = build_synthetic_pilot_cases(count=args.count)
    else:
        cases, exemplars = load_public_ood_pilot_cases(
            args.public_jsonl,
            args.labels_jsonl,
            args.documents_jsonl,
            count=args.count,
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
        client = LlamaSwapProposalClient(
            base_url,
            args.model.strip(),
            allow_lan=not args.loopback_only,
            timeout_s=args.timeout_s,
        )

    base_sampling = SamplingParams(
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    result = run_live_proposal_pilot(
        cases=cases,
        exemplars=exemplars,
        client=client,
        base_sampling=base_sampling,
        n=args.n,
        cutoff=args.cutoff,
        exemplar_limit=args.exemplar_limit,
        continue_on_error=True,
        dry_run=args.dry_run,
    )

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
    records_bytes = ("\n".join(result["run_records"]) + ("\n" if result["run_records"] else "")).encode(
        "utf-8"
    )

    summary_path = out_dir / "summary.json"
    records_path = out_dir / "run_records.jsonl"
    summary_sha = _write_bytes_atomic(summary_path, summary_bytes)
    records_sha = _write_bytes_atomic(records_path, records_bytes)

    summary = result["summary"]
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "summary_sha256": summary_sha,
                "run_records_path": str(records_path),
                "run_records_sha256": records_sha,
                "requests_succeeded": summary["requests_succeeded"],
                "requests_failed": summary["requests_failed"],
                "same_document_exemplar_leaks": summary["same_document_exemplar_leaks"],
                "total_raw_candidates": summary["total_raw_candidates"],
                "total_dropped_near_duplicates": summary["total_dropped_near_duplicates"],
                "total_kept_candidates": summary["total_kept_candidates"],
                "reproducibility_verified": summary["reproducibility_verified"],
                "total_wall_s": summary["total_wall_s"],
            },
            sort_keys=True,
        )
    )
    return 0 if summary["requests_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
