"""Live public-OOD support-mapping pilot (G-07 / SP-01..SP-05, GE-04, BM-02).

Stdlib-only offline pilot exercising the existing support-mapping stack end-to-end
on public open-license OOD-01 documents and ``BAAI/bge-m3`` embeddings
(``/work/embed-write/output/distill-r313/``, read-only; zero private corpus text,
zero ``test_half``, ``$0.00`` USD):

1. ``retrieve`` (fast layer, pure CPU):
   - Streams public OOD-01 sentence metadata, LLM-built provisional move labels,
     and 1024-dim ``BAAI/bge-m3`` vectors from ``--distill-dir`` (read-only).
   - Runs ``SP-01`` ``analysis.claims.select_claims`` per document.
   - Runs ``SP-02`` ``analysis.retrieval.retrieve_candidates`` (``top_k=5``,
     same-level ``Level.SENTENCE`` only per I2, self-excluded, BGE-M3 cosine only
     per BM-02 — never FactCG or NLI for candidate ranking) on deterministically
     sampled claims (default 40, 1 per document, preferring claims with SP-04
     quantities).
   - Verifies ``SP-05`` ``emit_support_signals`` stays gated OFF under
     ``default_flags()`` (invariant I6) and validates I4 provenance on an in-memory
     opt-in check.

2. ``run-llm`` (slow layer, local ``llama-swap`` under a ``gq`` lease):
   - Constructs a deterministic stratified 30-pair subset (10 ``entailed_paraphrase``,
     10 ``numeric_conflict`` via deterministic ``SP-04`` quantity perturbation,
     10 ``unrelated_cross_doc`` hard negatives).
   - Calls ``SP-03`` ``llm_entailment_checker`` backed by ``GE-04`` ``LLMClient``
     (loopback/RFC1918 only, no proxies/redirects, <= 4 MiB response cap, no
     secret/body logging) + ``SP-03`` ``check_candidates`` with ``SP-04``
     ``check_consistency`` enabled.
   - Wires ``SP-03`` ``to_support_map`` -> ``SP-05`` ``unsupported_claims`` /
     ``unused_evidence`` and ``SP-03`` ``emit_confirmed_support_signals``
     (verifying I6 default-OFF and I4 opt-in provenance).

3. ``run``:
   - Executes ``retrieve`` and ``run-llm`` in sequence and writes counts-only
     ``summary.json`` atomically with ``0o600`` permissions (zero raw text).

Unwired in the live editor shell by design until gate ``G-07`` passes (I6).
Scale: streams ``vectors.jsonl`` one document at a time so vector memory is
bounded by active document size rather than the full corpus; ``documents.jsonl``
and ``labels.jsonl`` metadata maps scale O(sentences) (100k+ bound untested).
Residuals: all metrics are LLM-built / public-OOD provisional (``expert_count = 0``,
``$0.00`` USD, not a ``G-07`` gate verdict).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from analysis.claims import LabelledSentence, select_claims
from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
    EntailmentVerdict,
    check_candidates,
    emit_confirmed_support_signals,
    llm_entailment_checker,
    to_support_map,
)
from analysis.live_distill import (
    DEFAULT_PUBLIC_JSONL,
    FORBIDDEN_PATH_TOKENS,
    load_public_sentences,
)
from analysis.numbers import check_consistency, extract_quantities
from analysis.retrieval import (
    Candidate,
    EvidenceItem,
    retrieve_candidates,
    to_support_links,
)
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from analysis.support_signals import (
    SupportMap,
    emit_support_signals,
    unsupported_claims,
    unused_evidence,
)
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.vectors import Level, LevelVector, cosine

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/g07-support-pilot-r313")
DEFAULT_BENCH_OUT_DIR = Path("/work/embed-write/output/g07-support-retrieval-bench-r313")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_TIMEOUT_S = 60.0

DEFAULT_PILOT_CLAIM_MOVES: frozenset[str] = frozenset(
    {
        "propose_or_recommend",
        "report_finding_or_observation",
        "explain_mechanism_or_cause",
    }
)

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_NUM_SUB_RE = re.compile(
    r"[+-]?(?:"
    r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?"
    r"|[0-9]{1,3}(?:[ \u00a0][0-9]{3})+(?:\.[0-9]+)?"
    r"|[0-9]+[.,][0-9]+|\.[0-9]+|[0-9]+)"
)

BASIS_LABEL = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a G-07 gate verdict)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_distill_dir(distill_dir: Path | str) -> Path:
    """Validate read-only public OOD distill directory under an output/ directory."""
    resolved = Path(distill_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused distill_dir {distill_dir}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"Refused distill_dir {distill_dir}: must reside under an output/ directory"
        )
    if not resolved.is_dir():
        raise ValueError(f"distill_dir does not exist or is not a directory: {resolved}")
    for fname in ("documents.jsonl", "labels.jsonl", "vectors.jsonl"):
        if not (resolved / fname).is_file():
            raise ValueError(f"distill_dir missing required file: {resolved / fname}")
    return resolved


def validate_safe_out_dir(out_dir: Path | str) -> Path:
    """Refuse tracked repository output paths outside output/ or private corpus paths."""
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
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def write_json_atomic(path: Path | str, payload: Mapping[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return SHA-256 hex digest."""
    out_path = Path(path).resolve(strict=False)
    validate_safe_out_dir(out_path.parent)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digest


def validate_gateway_url(url: str) -> str:
    """Validate that a local gateway URL targets localhost, loopback, or RFC1918 LAN."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Gateway URL must be a non-empty string")
    raw = url.strip()
    if any(c.isspace() or ord(c) < 32 for c in raw):
        raise ValueError("Gateway URL must not contain whitespace or control characters")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Refused gateway URL with unsupported scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Refused gateway URL containing embedded credentials")
    if parsed.query or parsed.fragment or "?" in raw or "#" in raw:
        raise ValueError("Refused gateway URL containing query or fragment")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Refused gateway URL without hostname")

    is_allowed = host == "localhost"
    if not is_allowed:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            is_allowed = False
        else:
            if getattr(ip, "ipv4_mapped", None) is not None:
                is_allowed = False
            elif ip.is_loopback:
                is_allowed = True
            elif isinstance(ip, ipaddress.IPv4Address):
                is_allowed = any(ip in net for net in _RFC1918_NETWORKS)
    if not is_allowed:
        raise ValueError("Refused non-local/remote gateway URL (invariant I9 local-only)")
    return raw.rstrip("/")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise ValueError(f"Refused HTTP redirect ({code}) from local gateway")


def _read_api_key(api_key: str | None = None) -> str:
    """Read optional LLAMASWAP_API_KEY from arg, env, or local .env (never logged)."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    env_key = os.environ.get("LLAMASWAP_API_KEY", "").strip()
    if env_key:
        return env_key
    for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and not key.startswith("#") and key.strip() == "LLAMASWAP_API_KEY":
                    return value.strip().strip("\"'")
    return ""


def make_local_transport(
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
) -> Callable[[urllib.request.Request], Any]:
    """Build a proxy-free, redirect-free local HTTP transport for GE-04 LLMClient."""
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a positive finite number")
    resolved_key = _read_api_key(api_key)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )

    def _transport(request: urllib.request.Request) -> Any:
        if resolved_key:
            request.add_header("Authorization", f"Bearer {resolved_key}")
        try:
            return opener.open(request, timeout=float(timeout_s))
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Local gateway returned HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise ValueError(f"Local gateway connection error: {exc.reason}") from None

    return _transport


def build_local_llm_client(
    *,
    base_url: str = DEFAULT_GATEWAY_URL,
    model: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> LLMClient:
    """Create a GE-04 LLMClient restricted to localhost/loopback/RFC1918 endpoints."""
    validated_url = validate_gateway_url(base_url)
    effective_transport = (
        transport
        if transport is not None
        else make_local_transport(timeout_s=timeout_s, api_key=api_key)
    )
    # allow_remote=True permits validated RFC1918 LAN endpoints (e.g. 192.168.0.94)
    # while validate_gateway_url above strictly enforces loopback/RFC1918-only (I9).
    return LLMClient(
        validated_url,
        model.strip(),
        allow_remote=True,
        transport=effective_transport,
    )


def _format_perturbed_number(original_num: str, new_value: float) -> str:
    has_decimal = "." in original_num or ("," in original_num and not re.fullmatch(
        r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+", original_num
    ))
    if not has_decimal and abs(new_value - round(new_value)) < 1e-6:
        return str(int(round(new_value)))
    return f"{new_value:.2f}".rstrip("0").rstrip(".")


def _shift_value(val: float, is_percent: bool, *, shift_step: int = 0) -> float:
    if shift_step > 0:
        return val + 73.5 * shift_step
    if abs(val) < 1e-9:
        return 17.0
    if is_percent and abs(val) > 40.0:
        return val * 0.4
    return val * 2.5


def perturb_quantity_deterministic(text: str) -> str | None:
    """Deterministically perturb a quantity in text so SP-04 flags a mismatch.

    Returns None when SP-04 extracts no quantities from text.
    """
    quantities = extract_quantities(text)
    if not quantities:
        return None

    for shift_step in (0, 1, 2):
        # Perturb all extracted quantities on fallback step 2, else first quantity.
        targets = quantities if shift_step == 2 else [quantities[0]]
        parts: list[str] = []
        cursor = 0
        for q in targets:
            start, end = q.span
            parts.append(text[cursor:start])
            span_text = text[start:end]
            match = _NUM_SUB_RE.search(span_text)
            if match is None:
                parts.append(span_text)
            else:
                raw_num = match.group(0)
                cleaned = raw_num.replace(" ", "").replace("\u00a0", "")
                if re.fullmatch(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", cleaned):
                    cleaned = cleaned.replace(",", "")
                else:
                    cleaned = cleaned.replace(",", ".")
                orig_val = float(cleaned)
                new_val = _shift_value(
                    orig_val,
                    q.dimension == "percent",
                    shift_step=shift_step,
                )
                rep_num = _format_perturbed_number(raw_num, new_val)
                parts.append(
                    span_text[: match.start()] + rep_num + span_text[match.end() :]
                )
            cursor = end
        parts.append(text[cursor:])
        candidate = "".join(parts)
        if candidate != text and not check_consistency(candidate, (text,)).ok:
            return candidate

    return None


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "mean": 0.0,
        }
    mean_val = math.fsum(values) / len(values)
    return {
        "count": len(values),
        "min": round(min(values), 6),
        "p25": round(percentile(values, 25.0), 6),
        "median": round(percentile(values, 50.0), 6),
        "p75": round(percentile(values, 75.0), 6),
        "p95": round(percentile(values, 95.0), 6),
        "max": round(max(values), 6),
        "mean": round(mean_val, 6),
    }


def compute_auroc(labels: Sequence[int], probs: Sequence[float]) -> float | None:
    """Compute ROC AUC via exact pairwise Mann-Whitney rank statistic."""
    if len(labels) != len(probs):
        raise ValueError("labels and probs must have the same length")
    pos = [float(p) for y, p in zip(labels, probs) if y == 1]
    neg = [float(p) for y, p in zip(labels, probs) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 6)


def compute_binary_f1(labels: Sequence[int], preds: Sequence[int]) -> float:
    """Compute binary F1 for positive class == 1."""
    if len(labels) != len(preds):
        raise ValueError("labels and preds must have the same length")
    tp = sum(1 for y, yhat in zip(labels, preds) if y == 1 and yhat == 1)
    fp = sum(1 for y, yhat in zip(labels, preds) if y == 0 and yhat == 1)
    fn = sum(1 for y, yhat in zip(labels, preds) if y == 1 and yhat == 0)
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return round((2.0 * tp) / denom, 6)


def _validate_signal_provenance(signals: Sequence[Signal], expected_layer: str) -> bool:
    for sig in signals:
        if not isinstance(sig, Signal):
            return False
        if sig.level != "sentence" or sig.kind != "support":
            return False
        if sig.layer != expected_layer:
            return False
        if not isinstance(sig.method_ref, str) or not sig.method_ref.strip():
            return False
        if not isinstance(sig.computed_at, str) or not sig.computed_at.strip():
            return False
        if (
            isinstance(sig.confidence, bool)
            or not isinstance(sig.confidence, (int, float))
            or not math.isfinite(sig.confidence)
            or not (0.0 <= float(sig.confidence) <= 1.0)
        ):
            return False
    return True


@dataclass(frozen=True)
class _DistillMetadata:
    doc_to_nodes: dict[str, list[str]]
    node_to_doc: dict[str, str]
    node_to_label: dict[str, str]
    node_to_text: dict[str, str]
    node_to_area: dict[str, str]
    role_counts_all: dict[str, int]


def _load_distill_metadata(
    distill_dir: Path,
    public_jsonl: Path | None,
) -> _DistillMetadata:
    doc_to_nodes: dict[str, list[str]] = {}
    node_to_doc: dict[str, str] = {}
    inline_texts: dict[str, str] = {}

    with (distill_dir / "documents.jsonl").open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            did = row["document_id"]
            node_to_doc[nid] = did
            doc_to_nodes.setdefault(did, []).append(nid)
            if isinstance(row.get("text"), str) and row["text"].strip():
                inline_texts[nid] = row["text"].strip()

    node_to_label: dict[str, str] = {}
    role_counts: Counter[str] = Counter()
    with (distill_dir / "labels.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            lbl = row["label"]
            node_to_label[nid] = lbl
            role_counts[lbl] += 1

    node_to_text: dict[str, str] = dict(inline_texts)
    node_to_area: dict[str, str] = {}

    if len(node_to_text) < len(node_to_doc):
        effective_public = public_jsonl if public_jsonl is not None else DEFAULT_PUBLIC_JSONL
        pub_sents, _ = load_public_sentences(effective_public)
        for ps in pub_sents:
            if ps.node_id in node_to_doc:
                node_to_text[ps.node_id] = ps.text
                # Area prefix is embedded in document_id (e.g. arxiv_cs__...) or source
                node_to_area[ps.node_id] = ps.document_id.split("__", 1)[0]
    else:
        for nid, did in node_to_doc.items():
            node_to_area[nid] = did.split("__", 1)[0]

    missing_texts = len(node_to_doc) - len(node_to_text)
    if missing_texts > 0:
        raise ValueError(
            f"Missing sentence texts for {missing_texts} node_ids in {distill_dir}"
        )

    return _DistillMetadata(
        doc_to_nodes=doc_to_nodes,
        node_to_doc=node_to_doc,
        node_to_label=node_to_label,
        node_to_text=node_to_text,
        node_to_area=node_to_area,
        role_counts_all=dict(sorted(role_counts.items())),
    )


def run_retrieve(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    max_claims: int = 40,
    top_k: int = 5,
    claim_moves: frozenset[str] = DEFAULT_PILOT_CLAIM_MOVES,
    seed: int = 42,
    write_summary: bool = True,
) -> dict[str, Any]:
    """Exercise SP-01 claim selection, SP-02 BGE-M3 cosine retrieval, and SP-05 I6 gating."""
    resolved_distill = validate_distill_dir(distill_dir)
    resolved_out = validate_safe_out_dir(out_dir)
    pub_path = Path(public_jsonl) if public_jsonl is not None else None
    meta = _load_distill_metadata(resolved_distill, pub_path)

    # 1. SP-01 select_claims per document
    selected_claim_role_counts: Counter[str] = Counter()
    doc_claims: dict[str, list[str]] = {}
    total_claims_selected = 0

    for doc_id in sorted(meta.doc_to_nodes):
        node_ids = meta.doc_to_nodes[doc_id]
        labelled = [
            LabelledSentence(
                node_id=nid,
                level="sentence",
                move=meta.node_to_label[nid],
                confidence=1.0,
            )
            for nid in node_ids
            if nid in meta.node_to_label
        ]
        claims = select_claims(labelled, claim_moves=claim_moves, min_confidence=0.0)
        total_claims_selected += len(claims)
        for c in claims:
            selected_claim_role_counts[c.move] += 1
        if claims:
            doc_claims[doc_id] = [c.node_id for c in claims]

    # 2. Deterministic sample: 1 claim per doc across up to max_claims docs,
    # preferring claims containing SP-04 quantities.
    rng = random.Random(seed)
    sampled_claim_by_doc: dict[str, str] = {}
    sampled_claims_with_quantities = 0
    for doc_id in sorted(doc_claims):
        if len(sampled_claim_by_doc) >= max_claims:
            break
        candidates_for_doc = list(doc_claims[doc_id])
        qty_claims = [
            nid for nid in candidates_for_doc if extract_quantities(meta.node_to_text[nid])
        ]
        if qty_claims:
            chosen = qty_claims[rng.randrange(len(qty_claims))]
            sampled_claims_with_quantities += 1
        else:
            chosen = candidates_for_doc[rng.randrange(len(candidates_for_doc))]
        sampled_claim_by_doc[doc_id] = chosen

    # 3. Stream vectors.jsonl per document and run SP-02 retrieve_candidates (I2 sentence-only)
    target_docs = set(sampled_claim_by_doc.keys())
    expected_counts = {doc_id: len(meta.doc_to_nodes[doc_id]) for doc_id in target_docs}
    doc_vectors: dict[str, dict[str, LevelVector]] = {}
    vector_dim: int | None = None

    claim_latencies_ms: list[float] = []
    cosine_values: list[float] = []
    total_candidates = 0
    total_default_emitted = 0
    total_opt_in_signals = 0
    all_opt_in_provenance_valid = True
    unsupported_count = 0
    unused_evidence_count = 0
    computed_at = _utc_now_iso()
    flags_default = default_flags()
    flags_opt_in = {
        **flags_default,
        "support": SignalFlag(kind="support", gates=("G-07",), enabled=True),
    }

    def _process_doc(doc_id: str, vecs: dict[str, LevelVector]) -> None:
        nonlocal total_candidates, total_default_emitted, total_opt_in_signals
        nonlocal all_opt_in_provenance_valid, unsupported_count, unused_evidence_count
        claim_nid = sampled_claim_by_doc[doc_id]
        claim_vec = vecs[claim_nid]
        evidence_items = [
            EvidenceItem(node_id=nid, vector=vec, source="document")
            for nid, vec in vecs.items()
        ]
        t0 = time.perf_counter()
        retrieved = retrieve_candidates({claim_nid: claim_vec}, evidence_items, k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        claim_latencies_ms.append(elapsed_ms)

        cands = retrieved.get(claim_nid, [])
        total_candidates += len(cands)
        for c in cands:
            cosine_values.append(float(c.score))

        links = to_support_links(retrieved)
        evidence_ids = tuple(nid for nid in vecs if nid != claim_nid)
        smap = SupportMap(
            level="sentence",
            claim_ids=(claim_nid,),
            evidence_ids=evidence_ids,
            links=tuple(links),
        )
        # I6 check: default_flags() MUST emit 0 signals
        default_emitted = emit_support_signals(
            smap, computed_at=computed_at, flags=flags_default
        )
        total_default_emitted += len(default_emitted)

        # In-memory opt-in verification of SP-05 functions & I4 provenance
        unsup = unsupported_claims(smap, computed_at=computed_at)
        unused = unused_evidence(smap, computed_at=computed_at)
        opt_in_emitted = emit_support_signals(
            smap, computed_at=computed_at, flags=flags_opt_in
        )
        unsupported_count += len(unsup)
        unused_evidence_count += len(unused)
        total_opt_in_signals += len(opt_in_emitted)
        if not _validate_signal_provenance(opt_in_emitted, "provisional"):
            all_opt_in_provenance_valid = False

    with (resolved_distill / "vectors.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            did = meta.node_to_doc.get(nid)
            if did not in target_docs:
                continue
            raw_vec = row["vector"]
            if vector_dim is None:
                vector_dim = len(raw_vec)
            bucket = doc_vectors.setdefault(did, {})
            bucket[nid] = LevelVector(Level.SENTENCE, tuple(raw_vec))
            if len(bucket) == expected_counts[did]:
                _process_doc(did, doc_vectors.pop(did))

    # Flush any remaining documents whose vector count was smaller than metadata count
    for did in sorted(list(doc_vectors.keys())):
        if sampled_claim_by_doc[did] in doc_vectors[did]:
            _process_doc(did, doc_vectors.pop(did))

    result: dict[str, Any] = {
        "level": "sentence",
        "retrieval_method": "sp-02-bge-m3-cosine",
        "bm02_compliant_no_nli_or_factcg_ranking": True,
        "vector_dim": vector_dim or 0,
        "total_documents": len(meta.doc_to_nodes),
        "total_sentences": len(meta.node_to_doc),
        "role_counts_all_sentences": meta.role_counts_all,
        "claim_moves_targeted": sorted(claim_moves),
        "total_claims_selected": total_claims_selected,
        "selected_claims_by_role": dict(sorted(selected_claim_role_counts.items())),
        "sampled_claims": len(sampled_claim_by_doc),
        "sampled_claims_with_quantities": sampled_claims_with_quantities,
        "top_k": top_k,
        "total_candidates": total_candidates,
        "latency_ms": summarize_distribution(claim_latencies_ms),
        "cosine_scores": summarize_distribution(cosine_values),
        "i6_default_flag_emitted_signals": total_default_emitted,
        "sp05_opt_in_unsupported_claims": unsupported_count,
        "sp05_opt_in_unused_evidence": unused_evidence_count,
        "i4_opt_in_signal_count": total_opt_in_signals,
        "i4_opt_in_provenance_valid": all_opt_in_provenance_valid,
    }

    if write_summary:
        payload = {
            "schema": "g07-live-support-pilot-retrieve/1",
            "computed_at": computed_at,
            "basis": BASIS_LABEL,
            "expert_count": 0,
            "cost_usd": 0.0,
            "is_gate_verdict": False,
            "retrieval": result,
        }
        write_json_atomic(resolved_out / "retrieve_summary.json", payload)

    return result


@dataclass(frozen=True)
class _EvalPair:
    pair_id: str
    condition: str
    claim_id: str
    evidence_id: str
    claim_text: str
    evidence_text: str
    expected_entailed: int  # 1 for entailed_paraphrase, 0 otherwise


def _generate_faithful_paraphrase(
    client: LLMClient,
    evidence_text: str,
    sampling: SamplingParams,
) -> tuple[str, bool]:
    """Generate a faithful paraphrase preserving all facts and quantities.

    Falls back to a deterministic faithful restatement if the LLM output is empty
    or fails SP-04 numeric consistency against the evidence.
    """
    prompt = (
        "Rewrite the following sentence into a concise faithful paraphrase that is "
        "strictly entailed by the original sentence. Preserve every number, unit, "
        "and factual claim without adding new claims. Return only the paraphrased sentence.\n\n"
        f"Sentence:\n{evidence_text}\n"
    )
    try:
        raw = client.complete(prompt, sampling).strip()
        # Strip surrounding quotes if present
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
            raw = raw[1:-1].strip()
        if raw and check_consistency(raw, (evidence_text,)).ok:
            return raw, True
    except Exception:
        pass
    return f"According to the reported evidence, {evidence_text}", False


def _build_stratified_pairs(
    meta: _DistillMetadata,
    client: LLMClient,
    *,
    pairs_per_condition: int = 10,
    seed: int = 42,
    paraphrase_sampling: SamplingParams | None = None,
) -> tuple[list[_EvalPair], dict[str, int]]:
    """Build deterministic stratified 3*N pairs from public OOD-01 sentences."""
    rng = random.Random(seed)
    p_sampling = (
        paraphrase_sampling
        if paraphrase_sampling is not None
        else SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=256)
    )

    # Collect per-doc sentences containing SP-04 quantities and general sentences
    sorted_docs = sorted(meta.doc_to_nodes.keys())
    qty_by_doc: list[tuple[str, str]] = []
    any_by_doc: list[tuple[str, str]] = []

    for doc_id in sorted_docs:
        nids = meta.doc_to_nodes[doc_id]
        # Prefer claim-role sentences with reasonable length (>= 40 chars)
        claim_nids = [
            nid
            for nid in nids
            if meta.node_to_label.get(nid) in DEFAULT_PILOT_CLAIM_MOVES
            and len(meta.node_to_text[nid]) >= 40
        ]
        pool = claim_nids if claim_nids else [
            nid for nid in nids if len(meta.node_to_text[nid]) >= 40
        ] or nids

        qty_pool = [
            nid
            for nid in pool
            if perturb_quantity_deterministic(meta.node_to_text[nid]) is not None
        ]
        if qty_pool:
            qty_by_doc.append((doc_id, qty_pool[rng.randrange(len(qty_pool))]))
        if pool:
            any_by_doc.append((doc_id, pool[rng.randrange(len(pool))]))

    if len(qty_by_doc) < pairs_per_condition:
        # Supplement from additional quantity sentences across docs if fewer docs have quantities
        used_nids = {nid for _, nid in qty_by_doc}
        for doc_id in sorted_docs:
            for nid in meta.doc_to_nodes[doc_id]:
                if nid in used_nids:
                    continue
                if len(meta.node_to_text[nid]) >= 40 and perturb_quantity_deterministic(meta.node_to_text[nid]) is not None:
                    qty_by_doc.append((doc_id, nid))
                    used_nids.add(nid)
                    if len(qty_by_doc) >= pairs_per_condition:
                        break
            if len(qty_by_doc) >= pairs_per_condition:
                break

    if len(qty_by_doc) < pairs_per_condition or len(any_by_doc) < pairs_per_condition:
        raise ValueError(
            f"Insufficient public OOD sentences for {pairs_per_condition} pairs/condition "
            f"(qty={len(qty_by_doc)}, any={len(any_by_doc)})"
        )

    pairs: list[_EvalPair] = []
    llm_paraphrase_accepted = 0
    llm_paraphrase_fallback = 0

    # 1. entailed_paraphrase (N pairs from distinct docs)
    for idx in range(pairs_per_condition):
        doc_id, ev_nid = any_by_doc[idx]
        ev_text = meta.node_to_text[ev_nid]
        claim_text, used_llm = _generate_faithful_paraphrase(client, ev_text, p_sampling)
        if used_llm:
            llm_paraphrase_accepted += 1
        else:
            llm_paraphrase_fallback += 1
        pairs.append(
            _EvalPair(
                pair_id=f"entailed_{idx:02d}",
                condition="entailed_paraphrase",
                claim_id=f"claim::entailed_{idx:02d}::{ev_nid}",
                evidence_id=ev_nid,
                claim_text=claim_text,
                evidence_text=ev_text,
                expected_entailed=1,
            )
        )

    # 2. numeric_conflict (N pairs via deterministic SP-04 quantity perturbation)
    for idx in range(pairs_per_condition):
        _, ev_nid = qty_by_doc[idx]
        ev_text = meta.node_to_text[ev_nid]
        perturbed = perturb_quantity_deterministic(ev_text)
        if perturbed is None:
            raise ValueError(f"Failed deterministic quantity perturbation for {ev_nid}")
        pairs.append(
            _EvalPair(
                pair_id=f"numconflict_{idx:02d}",
                condition="numeric_conflict",
                claim_id=f"claim::numconflict_{idx:02d}::{ev_nid}",
                evidence_id=ev_nid,
                claim_text=perturbed,
                evidence_text=ev_text,
                expected_entailed=0,
            )
        )

    # 3. unrelated_cross_doc (N pairs from distinct docs & distinct areas where possible)
    n_any = len(any_by_doc)
    for idx in range(pairs_per_condition):
        claim_doc, claim_nid = any_by_doc[idx]
        claim_area = meta.node_to_area.get(claim_nid, "")
        # Pick an evidence doc from a different doc (and different area if available)
        chosen_ev: str | None = None
        for offset in range(1, n_any):
            ev_doc, ev_nid = any_by_doc[(idx + offset) % n_any]
            if ev_doc != claim_doc and meta.node_to_area.get(ev_nid, "") != claim_area:
                chosen_ev = ev_nid
                break
        if chosen_ev is None:
            for offset in range(1, n_any):
                ev_doc, ev_nid = any_by_doc[(idx + offset) % n_any]
                if ev_doc != claim_doc:
                    chosen_ev = ev_nid
                    break
        if chosen_ev is None:
            raise ValueError("Cannot form cross-doc negative with fewer than 2 documents")
        pairs.append(
            _EvalPair(
                pair_id=f"unrelated_{idx:02d}",
                condition="unrelated_cross_doc",
                claim_id=f"claim::unrelated_{idx:02d}::{claim_nid}",
                evidence_id=chosen_ev,
                claim_text=meta.node_to_text[claim_nid],
                evidence_text=meta.node_to_text[chosen_ev],
                expected_entailed=0,
            )
        )

    paraphrase_stats = {
        "llm_accepted": llm_paraphrase_accepted,
        "deterministic_fallback": llm_paraphrase_fallback,
    }
    return pairs, paraphrase_stats


def run_llm_entailment(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    pairs_per_condition: int = 10,
    seed: int = 42,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
    write_summary: bool = True,
) -> dict[str, Any]:
    """Run controlled synthetic perturbations + SP-03/SP-04/SP-05 slow-layer entailment."""
    resolved_distill = validate_distill_dir(distill_dir)
    resolved_out = validate_safe_out_dir(out_dir)
    pub_path = Path(public_jsonl) if public_jsonl is not None else None
    meta = _load_distill_metadata(resolved_distill, pub_path)

    client = build_local_llm_client(
        base_url=base_url,
        model=model,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    sampling = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=512)
    base_checker = llm_entailment_checker(client, sampling=sampling)

    pairs, paraphrase_stats = _build_stratified_pairs(
        meta,
        client,
        pairs_per_condition=pairs_per_condition,
        seed=seed,
    )

    by_condition: dict[str, dict[str, int]] = {
        "entailed_paraphrase": {
            LABEL_ENTAILS: 0,
            LABEL_NEUTRAL: 0,
            LABEL_CONTRADICTS: 0,
            "parse_error": 0,
        },
        "numeric_conflict": {
            LABEL_ENTAILS: 0,
            LABEL_NEUTRAL: 0,
            LABEL_CONTRADICTS: 0,
            "parse_error": 0,
        },
        "unrelated_cross_doc": {
            LABEL_ENTAILS: 0,
            LABEL_NEUTRAL: 0,
            LABEL_CONTRADICTS: 0,
            "parse_error": 0,
        },
    }

    latencies_ms: list[float] = []
    parse_errors = 0
    y_true: list[int] = []
    y_entail_prob: list[float] = []
    y_pred_entail: list[int] = []

    sp04_numeric_conflict_total = 0
    sp04_numeric_conflict_flagged = 0
    sp04_entailed_total = 0
    sp04_entailed_flagged = 0

    all_verdicts: dict[str, list[EntailmentVerdict]] = {}
    claim_ids: list[str] = []
    evidence_ids_seen: list[str] = []
    evidence_id_set: set[str] = set()

    for pair in pairs:
        claim_ids.append(pair.claim_id)
        if pair.evidence_id not in evidence_id_set:
            evidence_id_set.add(pair.evidence_id)
            evidence_ids_seen.append(pair.evidence_id)

        cand = Candidate(
            claim_id=pair.claim_id,
            evidence_id=pair.evidence_id,
            source="document",
            score=1.0,
            rank=1,
        )

        # Timed call through SP-03 check_candidates (with SP-04 check_quantities=True)
        t0 = time.perf_counter()
        try:
            verdict_map = check_candidates(
                {pair.claim_id: [cand]},
                {pair.claim_id: pair.claim_text},
                {pair.evidence_id: pair.evidence_text},
                entailment_fn=base_checker,
                check_quantities=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            verdict = verdict_map[pair.claim_id][0]
            all_verdicts[pair.claim_id] = [verdict]
            by_condition[pair.condition][verdict.label] += 1
            y_true.append(pair.expected_entailed)
            y_entail_prob.append(float(verdict.entailment_prob))
            y_pred_entail.append(1 if verdict.label == LABEL_ENTAILS else 0)

            q_report = verdict.quantity_report
            if pair.condition == "numeric_conflict":
                sp04_numeric_conflict_total += 1
                if q_report is not None and not q_report.ok:
                    sp04_numeric_conflict_flagged += 1
            elif pair.condition == "entailed_paraphrase":
                sp04_entailed_total += 1
                if q_report is not None and not q_report.ok:
                    sp04_entailed_flagged += 1
        except ValueError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            parse_errors += 1
            by_condition[pair.condition]["parse_error"] += 1
            # Still record SP-04 numeric consistency independently (I8 separation)
            q_report = check_consistency(pair.claim_text, (pair.evidence_text,))
            if pair.condition == "numeric_conflict":
                sp04_numeric_conflict_total += 1
                if not q_report.ok:
                    sp04_numeric_conflict_flagged += 1
            elif pair.condition == "entailed_paraphrase":
                sp04_entailed_total += 1
                if not q_report.ok:
                    sp04_entailed_flagged += 1

    # Wire SP-03 to_support_map -> SP-05 unsupported_claims / unused_evidence /
    # SP-03 emit_confirmed_support_signals
    computed_at = _utc_now_iso()
    support_map = to_support_map(
        all_verdicts,
        level="sentence",
        claim_ids=claim_ids,
        evidence_ids=evidence_ids_seen,
    )
    unsup_signals = unsupported_claims(support_map, computed_at=computed_at)
    unused_signals = unused_evidence(support_map, computed_at=computed_at)

    flags_default = default_flags()
    default_confirmed = emit_confirmed_support_signals(
        support_map,
        all_verdicts,
        computed_at=computed_at,
        flags=flags_default,
    )
    flags_opt_in = {
        **flags_default,
        "support": SignalFlag(kind="support", gates=("G-07",), enabled=True),
    }
    opt_in_confirmed = emit_confirmed_support_signals(
        support_map,
        all_verdicts,
        computed_at=computed_at,
        flags=flags_opt_in,
    )
    confirmed_provenance_valid = _validate_signal_provenance(
        opt_in_confirmed, "confirmed"
    )

    total_pairs = len(pairs)
    result: dict[str, Any] = {
        "model": model.strip(),
        "total_pairs": total_pairs,
        "pairs_per_condition": pairs_per_condition,
        "paraphrase_generation": paraphrase_stats,
        "by_condition": by_condition,
        "parse_errors": parse_errors,
        "parse_error_rate": round(parse_errors / total_pairs, 6) if total_pairs else 0.0,
        "auroc_entailed_vs_non_entailed": compute_auroc(y_true, y_entail_prob),
        "f1_entailed_vs_non_entailed": compute_binary_f1(y_true, y_pred_entail),
        "sp04_numeric_mismatch_rate_on_numeric_conflict": (
            round(sp04_numeric_conflict_flagged / sp04_numeric_conflict_total, 6)
            if sp04_numeric_conflict_total
            else 0.0
        ),
        "sp04_numeric_conflict_flagged": sp04_numeric_conflict_flagged,
        "sp04_numeric_conflict_total": sp04_numeric_conflict_total,
        "sp04_entailed_false_mismatch_rate": (
            round(sp04_entailed_flagged / sp04_entailed_total, 6)
            if sp04_entailed_total
            else 0.0
        ),
        "latency_ms": summarize_distribution(latencies_ms),
        "sp05_unsupported_claims": len(unsup_signals),
        "sp05_unused_evidence": len(unused_signals),
        "i6_default_flag_emitted_confirmed_signals": len(default_confirmed),
        "i4_opt_in_confirmed_signal_count": len(opt_in_confirmed),
        "i4_opt_in_confirmed_provenance_valid": confirmed_provenance_valid,
    }

    if write_summary:
        payload = {
            "schema": "g07-live-support-pilot-llm/1",
            "computed_at": computed_at,
            "basis": BASIS_LABEL,
            "expert_count": 0,
            "cost_usd": 0.0,
            "is_gate_verdict": False,
            "entailment": result,
        }
        write_json_atomic(resolved_out / "entailment_summary.json", payload)

    return result


def run_full_pilot(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    max_claims: int = 40,
    top_k: int = 5,
    pairs_per_condition: int = 10,
    seed: int = 42,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Run fast-layer retrieval + slow-layer LLM entailment and write atomic summary.json."""
    resolved_out = validate_safe_out_dir(out_dir)
    retrieval_res = run_retrieve(
        distill_dir=distill_dir,
        public_jsonl=public_jsonl,
        out_dir=resolved_out,
        max_claims=max_claims,
        top_k=top_k,
        seed=seed,
        write_summary=False,
    )
    entailment_res = run_llm_entailment(
        distill_dir=distill_dir,
        public_jsonl=public_jsonl,
        out_dir=resolved_out,
        model=model,
        base_url=base_url,
        pairs_per_condition=pairs_per_condition,
        seed=seed,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
        write_summary=False,
    )
    summary: dict[str, Any] = {
        "schema": "g07-live-support-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "invariants": {
            "I2_same_level_sentence_only": True,
            "I4_opt_in_provenance_valid": bool(
                retrieval_res["i4_opt_in_provenance_valid"]
                and entailment_res["i4_opt_in_confirmed_provenance_valid"]
            ),
            "I6_default_flags_support_enabled": default_flags()["support"].enabled,
            "I6_zero_default_emitted_signals": (
                retrieval_res["i6_default_flag_emitted_signals"] == 0
                and entailment_res["i6_default_flag_emitted_confirmed_signals"] == 0
            ),
            "I8_axes_kept_separate": True,
            "BM02_bge_m3_cosine_retrieval_only": True,
        },
        "retrieval": retrieval_res,
        "entailment": entailment_res,
    }
    summary_path = resolved_out / "summary.json"
    digest = write_json_atomic(summary_path, summary)
    summary["summary_sha256"] = digest
    return summary


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    node_ids: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_length: int = 512,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import GPU BGE-M3 CLS+L2 sentence embedding (offline, local_files_only=True)."""
    del node_ids
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")

    import contextlib  # noqa: PLC0415

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for _embed_bge_m3_cuda")

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model = model.to(device)
    model.eval()
    load_s = time.perf_counter() - t0

    use_bf16 = precision == "bf16"
    vectors: list[list[float]] = []
    t_infer = time.perf_counter()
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
            cls_emb = outputs.last_hidden_state[:, 0].float()
            norm_emb = F.normalize(cls_emb, p=2, dim=-1)
            vectors.extend(norm_emb.cpu().tolist())

    torch.cuda.synchronize(device)
    infer_s = time.perf_counter() - t_infer
    peak_vram_mb = round(
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2
    )

    del model, tokenizer
    torch.cuda.empty_cache()

    dim = len(vectors[0]) if vectors else 0
    return vectors, {
        "model_id": model_id,
        "device_name": device_name,
        "precision": precision,
        "local_files_only": True,
        "batch_size": batch_size,
        "sample_count": len(texts),
        "vector_dim": dim,
        "load_s": round(load_s, 4),
        "infer_s": round(infer_s, 4),
        "peak_vram_mb": peak_vram_mb,
    }


def run_bench_retrieval(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_BENCH_OUT_DIR,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_claims: int = 40,
    top_k: int = 5,
    claim_moves: frozenset[str] = DEFAULT_PILOT_CLAIM_MOVES,
    seed: int = 42,
    embed_fn: Callable[[Sequence[str], Sequence[str]], tuple[list[list[float]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Benchmark live BGE-M3 GPU embedding fidelity + SP-02 stdlib vs numpy retrieval."""
    resolved_distill = validate_distill_dir(distill_dir)
    resolved_out = validate_safe_out_dir(out_dir)
    pub_path = Path(public_jsonl) if public_jsonl is not None else None
    meta = _load_distill_metadata(resolved_distill, pub_path)

    # 1. SP-01 claim selection per document (same deterministic sampling as run_retrieve)
    doc_claims: dict[str, list[str]] = {}
    total_claims_selected = 0
    for doc_id in sorted(meta.doc_to_nodes):
        node_ids = meta.doc_to_nodes[doc_id]
        labelled = [
            LabelledSentence(
                node_id=nid,
                level="sentence",
                move=meta.node_to_label[nid],
                confidence=1.0,
            )
            for nid in node_ids
            if nid in meta.node_to_label
        ]
        claims = select_claims(labelled, claim_moves=claim_moves, min_confidence=0.0)
        total_claims_selected += len(claims)
        if claims:
            doc_claims[doc_id] = [c.node_id for c in claims]

    rng = random.Random(seed)
    sampled_claim_by_doc: dict[str, str] = {}
    for doc_id in sorted(doc_claims):
        if len(sampled_claim_by_doc) >= max_claims:
            break
        candidates_for_doc = list(doc_claims[doc_id])
        qty_claims = [
            nid for nid in candidates_for_doc if extract_quantities(meta.node_to_text[nid])
        ]
        if qty_claims:
            chosen = qty_claims[rng.randrange(len(qty_claims))]
        else:
            chosen = candidates_for_doc[rng.randrange(len(candidates_for_doc))]
        sampled_claim_by_doc[doc_id] = chosen

    # 2. Stream vectors.jsonl per document and benchmark SP-02 stdlib vs numpy
    target_docs = set(sampled_claim_by_doc.keys())
    expected_counts = {doc_id: len(meta.doc_to_nodes[doc_id]) for doc_id in target_docs}
    doc_vectors: dict[str, dict[str, LevelVector]] = {}
    cached_claim_vectors: dict[str, LevelVector] = {}
    vector_dim: int | None = None

    stdlib_latencies_ms: list[float] = []
    numpy_latencies_ms: list[float] = []
    numpy_doc_batch_latencies_ms: list[float] = []
    numpy_doc_batch_claims_total = 0
    total_candidates = 0
    top_k_id_mismatches = 0
    max_score_diff = 0.0
    total_default_emitted = 0
    computed_at = _utc_now_iso()
    flags_default = default_flags()

    def _bench_doc(doc_id: str, vecs: dict[str, LevelVector]) -> None:
        nonlocal total_candidates, top_k_id_mismatches, max_score_diff
        nonlocal total_default_emitted, numpy_doc_batch_claims_total
        claim_nid = sampled_claim_by_doc[doc_id]
        claim_vec = vecs[claim_nid]
        cached_claim_vectors[claim_nid] = claim_vec
        evidence_items = [
            EvidenceItem(node_id=nid, vector=vec, source="document")
            for nid, vec in vecs.items()
        ]

        t0 = time.perf_counter()
        res_std = retrieve_candidates(
            {claim_nid: claim_vec}, evidence_items, k=top_k, _use_numpy=False
        )
        stdlib_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        res_np = retrieve_candidates(
            {claim_nid: claim_vec}, evidence_items, k=top_k, _use_numpy=True
        )
        numpy_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        cands_std = res_std.get(claim_nid, [])
        cands_np = res_np.get(claim_nid, [])
        total_candidates += len(cands_np)
        if [(c.evidence_id, c.source, c.rank) for c in cands_std] != [
            (c.evidence_id, c.source, c.rank) for c in cands_np
        ]:
            top_k_id_mismatches += 1
        for sc, vc in zip(cands_std, cands_np):
            diff = abs(sc.score - vc.score)
            if diff > max_score_diff:
                max_score_diff = diff

        # Batch benchmark across all SP-01 claims in the document (numpy vectorized)
        doc_claim_vecs = {
            nid: vecs[nid] for nid in doc_claims.get(doc_id, ()) if nid in vecs
        }
        if doc_claim_vecs:
            t2 = time.perf_counter()
            retrieve_candidates(doc_claim_vecs, evidence_items, k=top_k, _use_numpy=True)
            numpy_doc_batch_latencies_ms.append((time.perf_counter() - t2) * 1000.0)
            numpy_doc_batch_claims_total += len(doc_claim_vecs)

        # Verify I6 default-OFF gating on retrieved links
        links = to_support_links(res_np)
        evidence_ids = tuple(nid for nid in vecs if nid != claim_nid)
        smap = SupportMap(
            level="sentence",
            claim_ids=(claim_nid,),
            evidence_ids=evidence_ids,
            links=tuple(links),
        )
        total_default_emitted += len(
            emit_support_signals(smap, computed_at=computed_at, flags=flags_default)
        )

    with (resolved_distill / "vectors.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            did = meta.node_to_doc.get(nid)
            if did not in target_docs:
                continue
            raw_vec = row["vector"]
            if vector_dim is None:
                vector_dim = len(raw_vec)
            bucket = doc_vectors.setdefault(did, {})
            bucket[nid] = LevelVector(Level.SENTENCE, tuple(raw_vec))
            if len(bucket) == expected_counts[did]:
                _bench_doc(did, doc_vectors.pop(did))

    for did in sorted(list(doc_vectors.keys())):
        if sampled_claim_by_doc[did] in doc_vectors[did]:
            _bench_doc(did, doc_vectors.pop(did))

    # 3. Live-embed the sampled claim sentences on RTX 3090 BAAI/bge-m3 and verify fidelity
    ordered_claim_nids = [
        sampled_claim_by_doc[doc_id]
        for doc_id in sorted(sampled_claim_by_doc)
        if sampled_claim_by_doc[doc_id] in cached_claim_vectors
    ]
    ordered_claim_texts = [meta.node_to_text[nid] for nid in ordered_claim_nids]

    if embed_fn is not None:
        live_raw_vecs, embed_meta = embed_fn(ordered_claim_texts, ordered_claim_nids)
    else:
        live_raw_vecs, embed_meta = _embed_bge_m3_cuda(
            ordered_claim_texts,
            ordered_claim_nids,
            model_id=model_id,
            precision=precision,
            batch_size=batch_size,
        )

    if len(live_raw_vecs) != len(ordered_claim_nids):
        raise ValueError(
            f"embed_fn returned {len(live_raw_vecs)} vectors for {len(ordered_claim_nids)} claims"
        )

    fidelity_cosines: list[float] = []
    fidelity_max_abs_diff = 0.0
    for nid, live_raw in zip(ordered_claim_nids, live_raw_vecs):
        live_lv = LevelVector(Level.SENTENCE, tuple(live_raw))
        cached_lv = cached_claim_vectors[nid]
        fidelity_cosines.append(min(1.0, max(-1.0, cosine(live_lv, cached_lv))))
        for a, b in zip(live_lv.values, cached_lv.values):
            d = abs(a - b)
            if d > fidelity_max_abs_diff:
                fidelity_max_abs_diff = d

    stdlib_dist = summarize_distribution(stdlib_latencies_ms)
    numpy_dist = summarize_distribution(numpy_latencies_ms)
    stdlib_total_ms = math.fsum(stdlib_latencies_ms)
    numpy_total_ms = math.fsum(numpy_latencies_ms)
    batch_total_ms = math.fsum(numpy_doc_batch_latencies_ms)
    benchmarked_claims = len(stdlib_latencies_ms)

    def _safe_ratio(num: float, den: float) -> float:
        return round(num / den, 4) if den > 0.0 else 0.0

    summary: dict[str, Any] = {
        "schema": "g07-support-retrieval-bench/1",
        "computed_at": computed_at,
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "invariants": {
            "I2_same_level_sentence_only": True,
            "I6_default_flags_support_enabled": default_flags()["support"].enabled,
            "I6_zero_default_emitted_signals": total_default_emitted == 0,
            "I8_axes_kept_separate": True,
            "BM02_bge_m3_cosine_retrieval_only": True,
        },
        "live_embedding": {
            **embed_meta,
            "cosine_fidelity": summarize_distribution(fidelity_cosines),
            "max_abs_element_diff": round(fidelity_max_abs_diff, 8),
        },
        "retrieval_benchmark": {
            "level": "sentence",
            "retrieval_method": "sp-02-bge-m3-cosine",
            "vector_dim": vector_dim or 0,
            "total_documents": len(meta.doc_to_nodes),
            "total_sentences": len(meta.node_to_doc),
            "total_claims_selected": total_claims_selected,
            "benchmarked_claims": benchmarked_claims,
            "top_k": top_k,
            "total_candidates": total_candidates,
            "top_k_id_mismatches": top_k_id_mismatches,
            "top_k_id_parity_rate": (
                round((benchmarked_claims - top_k_id_mismatches) / benchmarked_claims, 6)
                if benchmarked_claims
                else 1.0
            ),
            "max_score_diff": max_score_diff,
            "stdlib_latency_ms": stdlib_dist,
            "stdlib_total_ms": round(stdlib_total_ms, 4),
            "numpy_latency_ms": numpy_dist,
            "numpy_total_ms": round(numpy_total_ms, 4),
            "speedup_median": _safe_ratio(stdlib_dist["median"], numpy_dist["median"]),
            "speedup_p95": _safe_ratio(stdlib_dist["p95"], numpy_dist["p95"]),
            "speedup_total": _safe_ratio(stdlib_total_ms, numpy_total_ms),
            "numpy_all_claims_batch": {
                "documents": len(numpy_doc_batch_latencies_ms),
                "total_claims": numpy_doc_batch_claims_total,
                "doc_latency_ms": summarize_distribution(numpy_doc_batch_latencies_ms),
                "total_ms": round(batch_total_ms, 4),
                "per_claim_mean_ms": (
                    round(batch_total_ms / numpy_doc_batch_claims_total, 6)
                    if numpy_doc_batch_claims_total
                    else 0.0
                ),
            },
            "i6_default_flag_emitted_signals": total_default_emitted,
        },
    }

    summary_path = resolved_out / "summary.json"
    digest = write_json_atomic(summary_path, summary)
    summary["summary_sha256"] = digest
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.live_support_pilot",
        description="Live public-OOD support-mapping pilot (G-07 / SP-01..SP-05).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("retrieve", "run-llm", "run", "bench-retrieval"):
        p = sub.add_parser(name)
        p.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
        p.add_argument("--public-jsonl", type=Path, default=None)
        p.add_argument(
            "--out",
            type=Path,
            default=DEFAULT_BENCH_OUT_DIR if name == "bench-retrieval" else DEFAULT_OUT_DIR,
        )
        p.add_argument("--seed", type=int, default=42)
        if name in ("retrieve", "run", "bench-retrieval"):
            p.add_argument("--max-claims", type=int, default=40)
            p.add_argument("--top-k", type=int, default=5)
        if name == "bench-retrieval":
            p.add_argument("--model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
            p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp32"))
            p.add_argument("--batch-size", type=int, default=32)
        if name in ("run-llm", "run"):
            p.add_argument("--model", type=str, required=True)
            p.add_argument("--base-url", type=str, default=DEFAULT_GATEWAY_URL)
            p.add_argument("--pairs-per-condition", type=int, default=10)
            p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "retrieve":
        res = run_retrieve(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            max_claims=args.max_claims,
            top_k=args.top_k,
            seed=args.seed,
            write_summary=True,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "run-llm":
        res = run_llm_entailment(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            pairs_per_condition=args.pairs_per_condition,
            seed=args.seed,
            timeout_s=args.timeout_s,
            write_summary=True,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "run":
        res = run_full_pilot(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            max_claims=args.max_claims,
            top_k=args.top_k,
            pairs_per_condition=args.pairs_per_condition,
            seed=args.seed,
            timeout_s=args.timeout_s,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "bench-retrieval":
        res = run_bench_retrieval(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model_id=args.model_id,
            precision=args.precision,
            batch_size=args.batch_size,
            max_claims=args.max_claims,
            top_k=args.top_k,
            seed=args.seed,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
