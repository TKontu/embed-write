"""Live public-OOD move-preservation pilot (VF-01 / VF-07 / VF-09 / LY-04 / GE-04).

Pure-stdlib offline/local-only pilot connecting the real CPU ONNX fast move
classifier (``r313-mlp-candidate.onnx``, ``CPUExecutionProvider``,
``intra_op_num_threads=1``) and a live local ``llama-swap`` slow-layer move
reviewer (``GE-04`` ``LLMClient`` over loopback/RFC1918 LAN) through
``service/move_check.py`` (``VF-01``), ``service/verify_panel.py`` (``VF-07``),
and ``service/proposal_rerank.py`` (``VF-09``) over held-out public open-license
OOD-01 passages from ``/work/embed-write/output/distill-r313/`` (read-only).

Invariants upheld:
- **I2 (same-level embeddings only):** sentence-level ``LevelVector(Level.SENTENCE, ...)``
  passed to ``OnnxClassifier.predict_one(..., level="sentence")``.
- **I4 / LY-04 (layer provenance and precedence):** slow-layer ``confirmed``
  predictions supersede fast-layer ``provisional`` predictions while retaining
  both and ``layers_agree`` without blending confidences; HTTP/parse errors fall
  back cleanly to ``provisional``.
- **I5 (expert decides):** reporting-only; never auto-applies or acts as a gate
  verdict. All figures are explicitly labeled **LLM-built / public-OOD
  provisional** (``expert_count = 0``, ``$0.00`` USD).
- **I6 (gated capabilities default off):** verifies ``move_axis_entry(..., require_gate=True)``
  and ``build_full_panel(..., require_gate=True)`` return ``status="not_available"``
  with ``0`` fast/slow invocations while ``G-02``/``G-05`` are unpassed, and
  ``filter_candidates`` keeps ``G-08`` ``gate_active == False``.
- **I8 (no aggregate score):** strictly separate axes and lexicographic rerank
  order; zero combined/composite/overall score fields (``VF-10`` lint clean).
- **I9 (local-only, zero private data, zero top-level ML imports):** lazy
  ``onnxruntime`` import via ``analysis.onnx_export.OnnxClassifier`` only inside
  the fast-classifier loader; loopback/RFC1918-only HTTP transport with proxies
  disabled, redirects refused, and bounded response reads; public-only input and
  non-tracked output path guards; counts-only ``0o600`` atomic JSON summary with
  zero raw corpus text.

Connections / scale:
    Unwired in live proposal UI by design until ``UX-01``/``UX-02`` UI wiring
    and gates ``G-02``/``G-05`` pass. Streams ``vectors.jsonl`` and retains only
    vectors for the selected candidate pairs (``O(n_pairs)`` vector memory);
    ``documents.jsonl`` and ``labels.jsonl`` metadata scale ``O(sentences)``
    (100k+-sentence scale untested).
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

from analysis.signals import lint_non_directive_label
from analysis.training_set import _held_out
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.move_check import (
    LAYER_CONFIRMED,
    LAYER_PROVISIONAL,
    MOVE_AXIS,
    REQUIRED_GATES,
    MovePrediction,
    MovePreservationResult,
    check_move_preservation,
    move_axis_entry,
)
from service.proposal_filter import filter_candidates
from service.proposal_rerank import rerank_filtered
from service.vectors import Level, LevelVector
from service.verify_panel import build_full_panel

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_ONNX_NAME = "r313-mlp-candidate.onnx"
DEFAULT_OUT_DIR = Path("/work/embed-write/output/vf01-move-check-pilot-r313")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_TIMEOUT_S = 60.0
MAX_RESPONSE_BYTES = 4 * 1024 * 1024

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
VALID_FAST_CLASSIFIERS: tuple[str, ...] = ("onnx", "modernbert-hf")
MODERNBERT_SCORES_SCHEMA = "vf01-modernbert-fast-scores/1"

D161_ROLES: tuple[str, ...] = (
    "provide_background_or_context",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "compare_or_contrast",
    "state_limitation_or_caveat",
    "propose_or_recommend",
    "other",
)
_D161_ROLE_SET: frozenset[str] = frozenset(D161_ROLES)

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE
)

BASIS_LABEL = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a gate verdict)"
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


def validate_onnx_path(onnx_path: Path | str) -> Path:
    """Validate local ONNX model path (refuse forbidden private path tokens)."""
    resolved = Path(onnx_path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused onnx_path {onnx_path}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_file():
        raise ValueError(f"ONNX model file does not exist: {resolved}")
    return resolved


def validate_model_dir(model_dir: Path | str) -> Path:
    """Validate local HF ModernBERT model directory (refuse forbidden private tokens)."""
    resolved = Path(model_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused model_dir {model_dir}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_dir():
        raise ValueError(f"ModernBERT model directory does not exist: {resolved}")
    return resolved


def validate_modernbert_scores_path(scores_path: Path | str) -> Path:
    """Validate pre-scored ModernBERT predictions JSON path."""
    resolved = Path(scores_path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused modernbert_scores {scores_path}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_file():
        raise ValueError(f"ModernBERT scores file does not exist: {resolved}")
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
    """Read optional LOCAL_LLM_API_KEY / LLAMASWAP_API_KEY from arg, env, or local .env."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        env_key = os.environ.get(env_name, "").strip()
        if env_key:
            return env_key
    for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            env_map: dict[str, str] = {}
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and not key.startswith("#"):
                    env_map[key.strip()] = value.strip().strip("\"'")
            for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
                val = env_map.get(env_name, "").strip()
                if val:
                    return val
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
    return LLMClient(
        validated_url,
        model.strip(),
        allow_remote=True,
        transport=effective_transport,
    )


def render_slow_move_prompt(candidate_text: str) -> str:
    """Render a strictly non-directive D-161 move classification prompt for one sentence."""
    if not isinstance(candidate_text, str) or not candidate_text.strip():
        raise ValueError("candidate_text must be a non-empty string")
    roles_block = ", ".join(D161_ROLES)
    header = (
        "Task: Assign the sentence below one descriptive rhetorical move from the fixed taxonomy.\n"
        f"Allowed moves: {roles_block}.\n"
        'Return only a JSON object with keys "move" (one of the allowed moves) and '
        '"confidence" (a finite number between 0.0 and 1.0).\n'
        "Return no commentary outside the JSON object.\n"
    )
    lint_non_directive_label(header)
    return f"{header}Sentence:\n{candidate_text.strip()}\n"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _extract_json_payload(raw_text: str) -> str:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_slow_move_response(
    raw_text: str,
    *,
    allowed_moves: Sequence[str] = D161_ROLES,
) -> tuple[str, float]:
    """Strictly parse a slow-layer JSON object ``{"move", "confidence"}`` without echoing raw text."""
    if not isinstance(raw_text, str):
        raise ValueError("Slow move response must be a string")
    allowed = frozenset(allowed_moves)
    candidate = _extract_json_payload(raw_text)
    try:
        parsed = json.loads(candidate, parse_constant=_reject_json_constant)
    except (ValueError, TypeError):
        raise ValueError("Invalid JSON payload in slow move response") from None

    if not isinstance(parsed, dict):
        raise ValueError("Slow move response must be a JSON object")

    move = parsed.get("move")
    conf = parsed.get("confidence")
    if not isinstance(move, str) or move not in allowed:
        raise ValueError("Slow move response has missing or invalid move label")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        raise ValueError("Slow move response confidence must be a finite number")
    conf_f = float(conf)
    if not math.isfinite(conf_f) or not (0.0 <= conf_f <= 1.0):
        raise ValueError("Slow move response confidence out of [0.0, 1.0]")
    return move, conf_f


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


def summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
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


def _binary_metrics(
    expected: Sequence[bool],
    predicted: Sequence[bool],
) -> dict[str, Any]:
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted must have equal length")
    tp = sum(1 for y, yhat in zip(expected, predicted) if y and yhat)
    fp = sum(1 for y, yhat in zip(expected, predicted) if (not y) and yhat)
    tn = sum(1 for y, yhat in zip(expected, predicted) if (not y) and (not yhat))
    fn = sum(1 for y, yhat in zip(expected, predicted) if y and (not yhat))
    total = len(expected)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    pos_total = tp + fn
    neg_total = tn + fp
    return {
        "count": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "same_move_preserved_rate": round(tp / pos_total, 6) if pos_total else 0.0,
        "cross_move_not_preserved_rate": round(tn / neg_total, 6) if neg_total else 0.0,
    }


@dataclass(frozen=True)
class _SentenceRecord:
    node_id: str
    document_id: str
    label: str
    text: str


@dataclass(frozen=True)
class _CandidatePair:
    pair_id: str
    condition: str  # "same_move" | "cross_move"
    expected_preserved: bool
    original: _SentenceRecord
    candidate: _SentenceRecord


def _load_held_out_sentences(
    distill_dir: Path,
    *,
    public_jsonl: Path | None,
    held_out_seed: int,
    held_out_fraction: float,
) -> tuple[list[_SentenceRecord], int, int]:
    """Load public OOD-01 held-out sentences and return (records, total_docs, held_out_docs)."""
    node_to_doc: dict[str, str] = {}
    inline_texts: dict[str, str] = {}
    all_docs: set[str] = set()

    with (distill_dir / "documents.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            did = row["document_id"]
            node_to_doc[nid] = did
            all_docs.add(did)
            if isinstance(row.get("text"), str) and row["text"].strip():
                inline_texts[nid] = row["text"].strip()

    held_out_docs = {
        did for did in all_docs if _held_out(did, held_out_seed, held_out_fraction)
    }

    node_to_label: dict[str, str] = {}
    with (distill_dir / "labels.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            if node_to_doc.get(nid) in held_out_docs:
                node_to_label[nid] = row["label"]

    node_to_text: dict[str, str] = {
        nid: inline_texts[nid] for nid in node_to_label if nid in inline_texts
    }
    if len(node_to_text) < len(node_to_label):
        from analysis.live_distill import load_public_sentences

        effective_public = (
            public_jsonl if public_jsonl is not None else DEFAULT_PUBLIC_JSONL
        )
        pub_sents, _ = load_public_sentences(effective_public)
        for ps in pub_sents:
            if ps.node_id in node_to_label:
                node_to_text[ps.node_id] = ps.text

    records: list[_SentenceRecord] = []
    for nid in sorted(node_to_label):
        text = node_to_text.get(nid, "").strip()
        if not text:
            continue
        records.append(
            _SentenceRecord(
                node_id=nid,
                document_id=node_to_doc[nid],
                label=node_to_label[nid],
                text=text,
            )
        )
    return records, len(all_docs), len(held_out_docs)


def _select_stratified_pairs(
    records: Sequence[_SentenceRecord],
    *,
    n_same: int,
    n_cross: int,
    seed: int,
) -> list[_CandidatePair]:
    """Deterministically select stratified same-move and cross-move pairs from distinct docs."""
    rng = random.Random(seed)
    by_move: dict[str, list[_SentenceRecord]] = {}
    for rec in records:
        by_move.setdefault(rec.label, []).append(rec)

    moves_sorted = sorted(by_move)
    for move in moves_sorted:
        by_move[move].sort(key=lambda r: (r.document_id, r.node_id))
        rng.shuffle(by_move[move])

    # Moves with >= 2 distinct documents can form same-move cross-document pairs
    same_eligible_moves = [
        m for m in moves_sorted if len({r.document_id for r in by_move[m]}) >= 2
    ]
    if n_same > 0 and not same_eligible_moves:
        raise ValueError("No move has sentences across >= 2 distinct held-out documents")

    used_candidate_ids: set[str] = set()
    same_pairs: list[_CandidatePair] = []
    move_cursor = 0
    stalls = 0
    while len(same_pairs) < n_same and stalls < len(same_eligible_moves) * 3:
        move = same_eligible_moves[move_cursor % len(same_eligible_moves)]
        move_cursor += 1
        pool = by_move[move]
        found: tuple[_SentenceRecord, _SentenceRecord] | None = None
        for cand in pool:
            if cand.node_id in used_candidate_ids:
                continue
            for orig in pool:
                if orig.document_id != cand.document_id:
                    found = (orig, cand)
                    break
            if found is not None:
                break
        if found is None:
            stalls += 1
            continue
        stalls = 0
        orig, cand = found
        used_candidate_ids.add(cand.node_id)
        same_pairs.append(
            _CandidatePair(
                pair_id=f"same-{len(same_pairs) + 1:02d}",
                condition="same_move",
                expected_preserved=True,
                original=orig,
                candidate=cand,
            )
        )

    if len(same_pairs) < n_same:
        raise ValueError(
            f"Could only construct {len(same_pairs)} same-move distinct-doc pairs (requested {n_same})"
        )

    # Cross-move pairs: intended_move != candidate.label AND distinct documents
    if n_cross > 0 and len(moves_sorted) < 2:
        raise ValueError("Need at least 2 distinct moves for cross-move pairs")

    cross_pairs: list[_CandidatePair] = []
    move_cursor = 0
    stalls = 0
    while len(cross_pairs) < n_cross and stalls < len(moves_sorted) * 3:
        intended_move = moves_sorted[move_cursor % len(moves_sorted)]
        move_cursor += 1
        orig_pool = by_move[intended_move]
        other_moves = [m for m in moves_sorted if m != intended_move]
        rng.shuffle(other_moves)
        found = None
        for other_move in other_moves:
            for cand in by_move[other_move]:
                if cand.node_id in used_candidate_ids:
                    continue
                for orig in orig_pool:
                    if orig.document_id != cand.document_id:
                        found = (orig, cand)
                        break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            stalls += 1
            continue
        stalls = 0
        orig, cand = found
        used_candidate_ids.add(cand.node_id)
        cross_pairs.append(
            _CandidatePair(
                pair_id=f"cross-{len(cross_pairs) + 1:02d}",
                condition="cross_move",
                expected_preserved=False,
                original=orig,
                candidate=cand,
            )
        )

    if len(cross_pairs) < n_cross:
        raise ValueError(
            f"Could only construct {len(cross_pairs)} cross-move distinct-doc pairs (requested {n_cross})"
        )

    return same_pairs + cross_pairs


def _stream_selected_vectors(
    distill_dir: Path,
    target_node_ids: set[str],
) -> dict[str, tuple[float, ...]]:
    """Stream vectors.jsonl and keep only vectors for target_node_ids (bounded memory)."""
    vectors: dict[str, tuple[float, ...]] = {}
    with (distill_dir / "vectors.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            if nid in target_node_ids:
                vectors[nid] = tuple(float(x) for x in row["vector"])
                if len(vectors) == len(target_node_ids):
                    break
    missing = target_node_ids - set(vectors)
    if missing:
        raise ValueError(f"Missing {len(missing)} candidate vectors in {distill_dir / 'vectors.jsonl'}")
    return vectors


def _default_fast_predictor_factory(
    onnx_path: Path,
) -> Callable[[tuple[float, ...], str], MovePrediction]:
    """Lazily load OnnxClassifier (CPUExecutionProvider, intra_op_num_threads=1)."""
    from analysis.onnx_export import OnnxClassifier

    clf = OnnxClassifier.load(onnx_path, intra_op_num_threads=1)
    source_tag = f"onnx:{onnx_path.stem}"

    def _predict(vec: tuple[float, ...], _text: str) -> MovePrediction:
        lv = LevelVector(Level.SENTENCE, vec)
        label, conf, _probs = clf.predict_one(lv, level="sentence")
        return MovePrediction(
            move=label,
            confidence=float(conf),
            layer=LAYER_PROVISIONAL,
            source=source_tag,
        )

    return _predict


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_gq_lease_id(explicit: str | None = None) -> str | None:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    for env_key in ("GQ_LEASE_ID", "GPUQUEUE_LEASE_ID"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def _default_modernbert_scorer_factory(
    model_dir: Path,
    *,
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
) -> tuple[Callable[[str, str], tuple[str, float, bool]], dict[str, Any]]:
    """Lazily load ModernBertFastPathScorer (bf16 SDPA on CUDA, local_files_only=True)."""
    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    scorer = ModernBertFastPathScorer(
        model_dir,
        device=device,
        precision=precision,
        operating_point=operating_point,
        warmup_passes=2,
    )

    sync_fn: Callable[[], None] | None = None
    get_peak_vram_mb: Callable[[], float] | None = None
    if scorer.device == "cuda":
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sync_fn = torch.cuda.synchronize
        get_peak_vram_mb = lambda: round(
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2
        )

    def _score_one(node_id: str, text: str) -> tuple[str, float, bool]:
        preds = scorer.score_section(
            f"vf01:{node_id}",
            [SectionNode(node_id=node_id, text=text)],
            live=True,
        )
        pred = preds[node_id]
        return pred.role_label, float(pred.role_confidence), bool(pred.role_accepted)

    meta: dict[str, Any] = {
        "device": scorer.device,
        "precision": scorer.precision,
        "operating_point": scorer.operating_point,
        "model_version": scorer.model_version,
        "model_load_seconds": scorer.model_load_seconds,
        "peak_vram_mb": 0.0,
        "sync_fn": sync_fn,
        "get_peak_vram_mb": get_peak_vram_mb,
    }
    return _score_one, meta


def score_modernbert(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR / "modernbert",
    n_same: int = 15,
    n_cross: int = 15,
    seed: int = 42,
    held_out_seed: int = 0,
    held_out_fraction: float = 0.2,
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
    gq_lease_id: str | None = None,
    scorer_factory: Callable[
        [Path],
        tuple[Callable[[str, str], tuple[str, float, bool]], Mapping[str, Any]],
    ]
    | None = None,
) -> dict[str, Any]:
    """Phase 1 (GPU): Score sampled public OOD-01 pairs with ModernBertFastPathScorer."""
    resolved_distill = validate_distill_dir(distill_dir)
    resolved_out = validate_safe_out_dir(out_dir)
    resolved_model_dir = (
        validate_model_dir(model_dir)
        if scorer_factory is None
        else Path(model_dir).resolve(strict=False)
    )
    pub_path = Path(public_jsonl) if public_jsonl is not None else None

    records, total_docs, held_out_docs = _load_held_out_sentences(
        resolved_distill,
        public_jsonl=pub_path,
        held_out_seed=held_out_seed,
        held_out_fraction=held_out_fraction,
    )
    pairs = _select_stratified_pairs(
        records, n_same=n_same, n_cross=n_cross, seed=seed
    )

    if scorer_factory is not None:
        score_one, raw_meta = scorer_factory(resolved_model_dir)
        meta = dict(raw_meta)
    else:
        score_one, meta = _default_modernbert_scorer_factory(
            resolved_model_dir,
            device=device,
            precision=precision,
            operating_point=operating_point,
        )

    sync_fn = meta.get("sync_fn")
    get_peak_vram_mb = meta.get("get_peak_vram_mb")
    model_version = str(meta.get("model_version", "modernbert-hf"))
    source_tag = f"modernbert-hf:{model_version}"

    predictions: list[dict[str, Any]] = []
    latency_ms_list: list[float] = []

    for pair in pairs:
        if callable(sync_fn):
            sync_fn()
        t0 = time.perf_counter()
        role_label, role_conf, role_accepted = score_one(
            pair.candidate.node_id, pair.candidate.text
        )
        if callable(sync_fn):
            sync_fn()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 6)
        if role_label not in _D161_ROLE_SET:
            raise ValueError(f"ModernBERT scorer returned unknown move label: {role_label!r}")
        if not math.isfinite(role_conf) or not (0.0 <= role_conf <= 1.0):
            raise ValueError(f"ModernBERT scorer returned invalid confidence: {role_conf!r}")
        latency_ms_list.append(elapsed_ms)
        predictions.append(
            {
                "pair_id": pair.pair_id,
                "node_id": pair.candidate.node_id,
                "intended_move": pair.original.label,
                "expected_preserved": pair.expected_preserved,
                "predicted_move": role_label,
                "confidence": round(float(role_conf), 6),
                "role_accepted": bool(role_accepted),
                "latency_ms": elapsed_ms,
                "source": source_tag,
            }
        )

    peak_vram_mb = (
        float(get_peak_vram_mb())
        if callable(get_peak_vram_mb)
        else float(meta.get("peak_vram_mb", 0.0))
    )
    resolved_lease = _detect_gq_lease_id(gq_lease_id)

    payload: dict[str, Any] = {
        "schema": MODERNBERT_SCORES_SCHEMA,
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "gq_lease_id": resolved_lease,
        "config": {
            "distill_dir": str(resolved_distill),
            "model_dir": str(resolved_model_dir),
            "device": str(meta.get("device", device)),
            "precision": str(meta.get("precision", precision or "bf16")),
            "operating_point": str(meta.get("operating_point", operating_point)),
            "model_version": model_version,
            "n_same": n_same,
            "n_cross": n_cross,
            "seed": seed,
            "held_out_seed": held_out_seed,
            "held_out_fraction": held_out_fraction,
        },
        "selection": {
            "total_documents": total_docs,
            "held_out_documents": held_out_docs,
            "held_out_sentences": len(records),
            "total_pairs": len(pairs),
            "same_move_pairs": sum(1 for p in pairs if p.condition == "same_move"),
            "cross_move_pairs": sum(1 for p in pairs if p.condition == "cross_move"),
            "distinct_doc_pairs": sum(
                1 for p in pairs if p.original.document_id != p.candidate.document_id
            ),
        },
        "telemetry": {
            "device": str(meta.get("device", device)),
            "precision": str(meta.get("precision", precision or "bf16")),
            "model_load_seconds": float(meta.get("model_load_seconds", 0.0)),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "latency_ms": summarize_distribution(latency_ms_list),
        },
        "predictions": predictions,
    }

    scores_path = resolved_out / "modernbert_fast_scores.json"
    scores_sha256 = write_json_atomic(scores_path, payload)
    return {
        **payload,
        "output": {
            "scores_path": str(scores_path),
            "scores_sha256": scores_sha256,
        },
    }


def _load_modernbert_scores(
    scores_path: Path | str,
) -> tuple[dict[str, tuple[MovePrediction, float]], dict[str, Any], str]:
    """Load pre-scored ModernBERT predictions JSON and validate schema/fields."""
    resolved = validate_modernbert_scores_path(scores_path)
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(payload, dict) or payload.get("schema") != MODERNBERT_SCORES_SCHEMA:
        raise ValueError(
            f"Invalid ModernBERT scores schema in {resolved}: expected {MODERNBERT_SCORES_SCHEMA!r}"
        )
    raw_preds = payload.get("predictions")
    if not isinstance(raw_preds, list) or not raw_preds:
        raise ValueError(f"ModernBERT scores file {resolved} has empty predictions list")

    by_node_id: dict[str, tuple[MovePrediction, float]] = {}
    for row in raw_preds:
        if not isinstance(row, dict):
            raise ValueError("ModernBERT prediction entry must be a JSON object")
        nid = row.get("node_id")
        move = row.get("predicted_move")
        conf = row.get("confidence")
        lat_ms = row.get("latency_ms", 0.0)
        source = str(row.get("source", "modernbert-hf"))
        if not isinstance(nid, str) or not nid:
            raise ValueError("ModernBERT prediction missing node_id")
        if not isinstance(move, str) or move not in _D161_ROLE_SET:
            raise ValueError(f"ModernBERT prediction has invalid move: {move!r}")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)):
            raise ValueError("ModernBERT prediction has invalid confidence")
        conf_f = float(conf)
        if not (0.0 <= conf_f <= 1.0):
            raise ValueError("ModernBERT prediction confidence out of [0.0, 1.0]")
        if isinstance(lat_ms, bool) or not isinstance(lat_ms, (int, float)) or not math.isfinite(float(lat_ms)):
            raise ValueError("ModernBERT prediction has invalid latency_ms")
        by_node_id[nid] = (
            MovePrediction(
                move=move,
                confidence=conf_f,
                layer=LAYER_PROVISIONAL,
                source=source,
            ),
            float(lat_ms),
        )
    return by_node_id, payload, digest


def run_pilot(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    onnx_path: Path | str | None = None,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    n_same: int = 15,
    n_cross: int = 15,
    seed: int = 42,
    held_out_seed: int = 0,
    held_out_fraction: float = 0.2,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    results_dir: Path = REPO_ROOT / "experiments" / "results",
    fast_classifier: str = "onnx",
    modernbert_scores_path: Path | str | None = None,
    gq_lease_id: str | None = None,
    fast_predictor_factory: Callable[
        [Path], Callable[[tuple[float, ...], str], MovePrediction]
    ]
    | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Run the VF-01 live public-OOD move-preservation pilot end-to-end."""
    if fast_classifier not in VALID_FAST_CLASSIFIERS:
        raise ValueError(
            f"Unsupported fast_classifier {fast_classifier!r}; expected one of {VALID_FAST_CLASSIFIERS}"
        )
    if fast_classifier == "modernbert-hf" and modernbert_scores_path is None:
        raise ValueError(
            "--modernbert-scores is required when --fast-classifier is 'modernbert-hf'"
        )

    resolved_distill = validate_distill_dir(distill_dir)
    resolved_onnx = validate_onnx_path(
        onnx_path if onnx_path is not None else resolved_distill / DEFAULT_ONNX_NAME
    )
    resolved_out = validate_safe_out_dir(out_dir)
    validated_url = validate_gateway_url(base_url)
    pub_path = Path(public_jsonl) if public_jsonl is not None else None

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model_id = model.strip()

    mb_scores_by_node: dict[str, tuple[MovePrediction, float]] | None = None
    mb_payload: dict[str, Any] | None = None
    mb_scores_sha256: str | None = None
    resolved_mb_scores: Path | None = None
    if fast_classifier == "modernbert-hf":
        assert modernbert_scores_path is not None
        resolved_mb_scores = validate_modernbert_scores_path(modernbert_scores_path)
        mb_scores_by_node, mb_payload, mb_scores_sha256 = _load_modernbert_scores(
            resolved_mb_scores
        )

    records, total_docs, held_out_docs = _load_held_out_sentences(
        resolved_distill,
        public_jsonl=pub_path,
        held_out_seed=held_out_seed,
        held_out_fraction=held_out_fraction,
    )
    pairs = _select_stratified_pairs(
        records, n_same=n_same, n_cross=n_cross, seed=seed
    )
    target_ids = {p.candidate.node_id for p in pairs}
    if mb_scores_by_node is not None:
        missing_mb = target_ids - set(mb_scores_by_node)
        if missing_mb:
            raise ValueError(
                f"ModernBERT scores file missing {len(missing_mb)} selected candidate node_ids"
            )

    candidate_vectors = _stream_selected_vectors(resolved_distill, target_ids)

    factory = (
        fast_predictor_factory
        if fast_predictor_factory is not None
        else _default_fast_predictor_factory
    )
    onnx_predict = factory(resolved_onnx)
    client = build_local_llm_client(
        base_url=validated_url,
        model=model_id,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    sampling = SamplingParams(
        seed=seed,
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
    )

    # Counters & accumulators
    i6_all_not_available = True
    i6_fast_calls = 0
    i6_slow_calls = 0

    fast_ms_list: list[float] = []
    onnx_ms_list: list[float] = []
    slow_ms_list: list[float] = []
    slow_http_errors = 0
    slow_parse_errors = 0

    confirmed_count = 0
    provisional_fallback_count = 0
    layers_agree_count = 0
    confirmed_supersedes_ok = True
    no_blending_ok = True

    expected_flags: list[bool] = []
    fast_preserved_flags: list[bool] = []
    effective_preserved_flags: list[bool] = []
    confirmed_expected_flags: list[bool] = []
    confirmed_preserved_flags: list[bool] = []

    fast_ref_exact = 0
    effective_ref_exact = 0
    confirmed_ref_exact = 0

    # Paired ONNX vs ModernBERT accumulators (populated when fast_classifier == "modernbert-hf")
    paired_onnx_fast_preserved: list[bool] = []
    paired_onnx_ref_exact = 0
    paired_slow_preserved: list[bool] = []
    paired_mb_vs_slow_preserved: list[bool] = []
    paired_onnx_vs_slow_preserved: list[bool] = []
    paired_mb_layers_agree = 0
    paired_onnx_layers_agree = 0
    paired_mb_slow_exact = 0
    paired_onnx_slow_exact = 0
    paired_mb_onnx_move_agree = 0

    evaluated_pairs: list[tuple[_CandidatePair, MovePreservationResult]] = []

    for pair in pairs:
        cand_vec = candidate_vectors[pair.candidate.node_id]

        def _primary_fast_call(vec: tuple[float, ...], text: str) -> tuple[MovePrediction, float]:
            if mb_scores_by_node is not None:
                pred, lat_ms = mb_scores_by_node[pair.candidate.node_id]
                return pred, lat_ms
            t0 = time.perf_counter()
            pred = onnx_predict(vec, text)
            return pred, (time.perf_counter() - t0) * 1000.0

        # 1. I6 check: move_axis_entry with require_gate=True must return not_available with 0 calls
        def _gated_fast(_text: str) -> MovePrediction:
            nonlocal i6_fast_calls
            i6_fast_calls += 1
            pred, _ = _primary_fast_call(cand_vec, _text)
            return pred

        def _gated_slow(_text: str, _intended: str) -> MovePrediction | None:
            nonlocal i6_slow_calls
            i6_slow_calls += 1
            return None

        gated_entry = move_axis_entry(
            pair.candidate.text,
            intended_move=pair.original.label,
            classifier_fn=_gated_fast,
            slow_confirm_fn=_gated_slow,
            results_dir=results_dir,
            require_gate=True,
        )
        if gated_entry.status != "not_available":
            i6_all_not_available = False

        # 2. Live fast + slow hooks (measured once per pair, replayed into move_axis_entry)
        cached_fast: list[MovePrediction] = []
        cached_slow: list[MovePrediction | None] = []

        def _live_fast(text: str) -> MovePrediction:
            if cached_fast:
                return cached_fast[0]
            pred, elapsed_ms = _primary_fast_call(cand_vec, text)
            fast_ms_list.append(elapsed_ms)
            if mb_scores_by_node is None:
                onnx_ms_list.append(elapsed_ms)
            cached_fast.append(pred)
            return pred

        def _live_slow(text: str, _intended: str) -> MovePrediction | None:
            nonlocal slow_http_errors, slow_parse_errors
            if cached_slow:
                return cached_slow[0]
            prompt = render_slow_move_prompt(text)
            t0 = time.perf_counter()
            try:
                raw_response = client.complete(prompt, sampling)
            except Exception:
                slow_ms_list.append((time.perf_counter() - t0) * 1000.0)
                slow_http_errors += 1
                cached_slow.append(None)
                return None
            slow_ms_list.append((time.perf_counter() - t0) * 1000.0)
            try:
                move_label, conf = parse_slow_move_response(raw_response)
            except ValueError:
                slow_parse_errors += 1
                cached_slow.append(None)
                return None
            pred = MovePrediction(
                move=move_label,
                confidence=conf,
                layer=LAYER_CONFIRMED,
                source=f"slow_llm:{model_id}",
            )
            cached_slow.append(pred)
            return pred

        res = check_move_preservation(
            pair.candidate.text,
            intended_move=pair.original.label,
            classifier_fn=_live_fast,
            slow_confirm_fn=_live_slow,
        )
        axis_entry = move_axis_entry(
            pair.candidate.text,
            intended_move=pair.original.label,
            classifier_fn=_live_fast,
            slow_confirm_fn=_live_slow,
            results_dir=results_dir,
            require_gate=False,
        )
        if axis_entry.status != "ok" or axis_entry.axis != MOVE_AXIS:
            raise RuntimeError("move_axis_entry(require_gate=False) failed to emit Move preserved axis")

        # Paired ONNX evaluation on the exact same cached slow-layer verdict
        if mb_scores_by_node is not None:
            t_onnx = time.perf_counter()
            onnx_pred = onnx_predict(cand_vec, pair.candidate.text)
            onnx_ms_list.append((time.perf_counter() - t_onnx) * 1000.0)
            onnx_res = check_move_preservation(
                pair.candidate.text,
                intended_move=pair.original.label,
                classifier_fn=lambda _t, _p=onnx_pred: _p,
                slow_confirm_fn=lambda _t, _m, _s=res.slow: _s,
            )
            paired_onnx_fast_preserved.append(onnx_pred.move == pair.original.label)
            if onnx_pred.move == pair.candidate.label:
                paired_onnx_ref_exact += 1
            if res.fast.move == onnx_pred.move:
                paired_mb_onnx_move_agree += 1
            if res.slow is not None:
                slow_pres = res.slow.move == pair.original.label
                paired_slow_preserved.append(slow_pres)
                paired_mb_vs_slow_preserved.append(res.fast.move == pair.original.label)
                paired_onnx_vs_slow_preserved.append(onnx_pred.move == pair.original.label)
                if res.layers_agree:
                    paired_mb_layers_agree += 1
                if onnx_res.layers_agree:
                    paired_onnx_layers_agree += 1
                if res.fast.move == res.slow.move:
                    paired_mb_slow_exact += 1
                if onnx_pred.move == res.slow.move:
                    paired_onnx_slow_exact += 1

        # LY-04 checks
        if res.slow is not None:
            confirmed_count += 1
            if res.layer != LAYER_CONFIRMED or res.predicted_move != res.slow.move:
                confirmed_supersedes_ok = False
            if res.confidence != res.slow.confidence:
                no_blending_ok = False
            if res.layers_agree:
                layers_agree_count += 1
            confirmed_expected_flags.append(pair.expected_preserved)
            confirmed_preserved_flags.append(res.preserved)
            if res.slow.move == pair.candidate.label:
                confirmed_ref_exact += 1
        else:
            provisional_fallback_count += 1
            if res.layer != LAYER_PROVISIONAL or res.predicted_move != res.fast.move:
                confirmed_supersedes_ok = False
            if res.confidence != res.fast.confidence:
                no_blending_ok = False

        expected_flags.append(pair.expected_preserved)
        fast_preserved_flags.append(res.fast.move == pair.original.label)
        effective_preserved_flags.append(res.preserved)
        if res.fast.move == pair.candidate.label:
            fast_ref_exact += 1
        if res.predicted_move == pair.candidate.label:
            effective_ref_exact += 1

        evaluated_pairs.append((pair, res))

    # 3. VF-07 (build_full_panel) + VF-09 (rerank_filtered) multi-candidate synthetic group
    preserved_items = [item for item in evaluated_pairs if item[1].preserved]
    not_preserved_items = [item for item in evaluated_pairs if not item[1].preserved]
    group_items: list[tuple[_CandidatePair, MovePreservationResult]] = []
    # Put not-preserved items first in input order so rerank must move preserved items ahead
    group_items.extend(not_preserved_items[:2])
    group_items.extend(preserved_items[:2])
    if not group_items:
        group_items = evaluated_pairs[:4]

    anchor_original = group_items[0][0].original.text
    group_candidates: list[str] = []
    group_panels = []
    i6_panel_not_available = True

    for pair, res in group_items:
        fast_pred = res.fast
        slow_pred = res.slow

        gated_panel = build_full_panel(
            anchor_original,
            pair.candidate.text,
            move_kwargs={
                "intended_move": pair.original.label,
                "classifier_fn": lambda _t, _p=fast_pred: _p,
                "slow_confirm_fn": lambda _t, _m, _s=slow_pred: _s,
            },
            results_dir=results_dir,
            require_gate=True,
        )
        if gated_panel.entry(MOVE_AXIS).status != "not_available":
            i6_panel_not_available = False

        panel = build_full_panel(
            anchor_original,
            pair.candidate.text,
            move_kwargs={
                "intended_move": pair.original.label,
                "classifier_fn": lambda _t, _p=fast_pred: _p,
                "slow_confirm_fn": lambda _t, _m, _s=slow_pred: _s,
            },
            results_dir=results_dir,
            require_gate=False,
        )
        group_candidates.append(pair.candidate.text)
        group_panels.append(panel)

    filtered = filter_candidates(
        group_candidates,
        group_panels,
        threshold=0.5,
        results_dir=results_dir,
    )
    reranked = rerank_filtered(filtered)

    # Verify preserved candidates precede not-preserved candidates in default rerank order
    seen_not_preserved = False
    preserved_before_not = True
    ranked_order_summary: list[dict[str, Any]] = []
    for item in reranked.visible:
        if item.move_preserved is False:
            seen_not_preserved = True
        elif item.move_preserved is True and seen_not_preserved:
            preserved_before_not = False
        entry_val = item.candidate.panel.entry(MOVE_AXIS).value or {}
        ranked_order_summary.append(
            {
                "rank": item.rank,
                "candidate_index": item.candidate.index,
                "move_preserved": item.move_preserved,
                "move_confidence": item.move_confidence,
                "layer": entry_val.get("layer"),
            }
        )

    fast_metrics = _binary_metrics(expected_flags, fast_preserved_flags)
    fast_metrics["reference_move_exact_match_count"] = fast_ref_exact
    fast_metrics["reference_move_exact_match_rate"] = (
        round(fast_ref_exact / len(pairs), 6) if pairs else 0.0
    )

    effective_metrics = _binary_metrics(expected_flags, effective_preserved_flags)
    effective_metrics["reference_move_exact_match_count"] = effective_ref_exact
    effective_metrics["reference_move_exact_match_rate"] = (
        round(effective_ref_exact / len(pairs), 6) if pairs else 0.0
    )

    confirmed_metrics = _binary_metrics(confirmed_expected_flags, confirmed_preserved_flags)
    confirmed_metrics["reference_move_exact_match_count"] = confirmed_ref_exact
    confirmed_metrics["reference_move_exact_match_rate"] = (
        round(confirmed_ref_exact / confirmed_count, 6) if confirmed_count else 0.0
    )

    same_dist = Counter(p.original.label for p in pairs if p.condition == "same_move")
    cross_intended_dist = Counter(
        p.original.label for p in pairs if p.condition == "cross_move"
    )
    cross_cand_dist = Counter(
        p.candidate.label for p in pairs if p.condition == "cross_move"
    )

    config_block: dict[str, Any] = {
        "fast_classifier": fast_classifier,
        "distill_dir": str(resolved_distill),
        "onnx_path": str(resolved_onnx),
        "onnx_sha256": _file_sha256(resolved_onnx),
        "model": model_id,
        "base_url": validated_url,
        "n_same": n_same,
        "n_cross": n_cross,
        "seed": seed,
        "held_out_seed": held_out_seed,
        "held_out_fraction": held_out_fraction,
    }
    if resolved_mb_scores is not None and mb_scores_sha256 is not None:
        config_block["modernbert_scores_path"] = str(resolved_mb_scores)
        config_block["modernbert_scores_sha256"] = mb_scores_sha256
        if mb_payload is not None:
            config_block["modernbert_score_gq_lease_id"] = mb_payload.get("gq_lease_id")
            config_block["modernbert_telemetry"] = mb_payload.get("telemetry")

    latency_block: dict[str, Any] = {
        "fast_onnx": summarize_distribution(onnx_ms_list),
        "slow_llm": summarize_distribution(slow_ms_list),
    }
    if mb_scores_by_node is not None:
        latency_block["fast_modernbert"] = summarize_distribution(fast_ms_list)

    summary: dict[str, Any] = {
        "schema": "vf01-live-move-check-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "gq_lease_id": _detect_gq_lease_id(gq_lease_id),
        "config": config_block,
        "selection": {
            "total_documents": total_docs,
            "held_out_documents": held_out_docs,
            "held_out_sentences": len(records),
            "total_pairs": len(pairs),
            "same_move_pairs": sum(1 for p in pairs if p.condition == "same_move"),
            "cross_move_pairs": sum(1 for p in pairs if p.condition == "cross_move"),
            "distinct_doc_pairs": sum(
                1 for p in pairs if p.original.document_id != p.candidate.document_id
            ),
            "same_move_distribution": dict(sorted(same_dist.items())),
            "cross_move_intended_distribution": dict(sorted(cross_intended_dist.items())),
            "cross_move_candidate_distribution": dict(sorted(cross_cand_dist.items())),
        },
        "i6_gate_check": {
            "required_gates": list(REQUIRED_GATES),
            "checked_pairs": len(pairs),
            "all_not_available": i6_all_not_available,
            "fast_calls_under_gate": i6_fast_calls,
            "slow_calls_under_gate": i6_slow_calls,
        },
        "ly04_reconciliation": {
            "total_pairs": len(pairs),
            "confirmed_count": confirmed_count,
            "provisional_fallback_count": provisional_fallback_count,
            "slow_http_errors": slow_http_errors,
            "slow_parse_errors": slow_parse_errors,
            "layers_agree_count": layers_agree_count,
            "layers_agree_rate": (
                round(layers_agree_count / confirmed_count, 6)
                if confirmed_count
                else 0.0
            ),
            "confirmed_supersedes_provisional_verified": confirmed_supersedes_ok,
            "no_confidence_blending_verified": no_blending_ok,
        },
        "preservation_metrics": {
            "fast_only": fast_metrics,
            "confirmed_or_effective": effective_metrics,
            "confirmed_only_subset": confirmed_metrics,
        },
        "latency_ms": latency_block,
        "vf07_vf09_panel_rerank": {
            "candidate_count": len(group_candidates),
            "ordering_kind": reranked.ordering_kind,
            "criteria": list(reranked.criteria),
            "g08_gate_active": filtered.gate_active,
            "hidden_count": reranked.hidden_count,
            "preserved_ranked_before_not_preserved": preserved_before_not,
            "i6_panel_move_axis_not_available": i6_panel_not_available,
            "ranked_order": ranked_order_summary,
        },
    }

    if mb_scores_by_node is not None:
        onnx_fast_metrics = _binary_metrics(expected_flags, paired_onnx_fast_preserved)
        onnx_fast_metrics["reference_move_exact_match_count"] = paired_onnx_ref_exact
        onnx_fast_metrics["reference_move_exact_match_rate"] = (
            round(paired_onnx_ref_exact / len(pairs), 6) if pairs else 0.0
        )

        mb_vs_slow = _binary_metrics(paired_slow_preserved, paired_mb_vs_slow_preserved)
        onnx_vs_slow = _binary_metrics(paired_slow_preserved, paired_onnx_vs_slow_preserved)

        mb_agree_rate = (
            round(paired_mb_layers_agree / confirmed_count, 6) if confirmed_count else 0.0
        )
        onnx_agree_rate = (
            round(paired_onnx_layers_agree / confirmed_count, 6) if confirmed_count else 0.0
        )
        summary["paired_comparison"] = {
            "confirmed_subset_count": confirmed_count,
            "modernbert_hf": {
                "fast_only": fast_metrics,
                "fast_vs_slow_confirmed": mb_vs_slow,
                "layers_agree_count": paired_mb_layers_agree,
                "layers_agree_rate": mb_agree_rate,
                "slow_move_exact_match_count": paired_mb_slow_exact,
                "slow_move_exact_match_rate": (
                    round(paired_mb_slow_exact / confirmed_count, 6)
                    if confirmed_count
                    else 0.0
                ),
            },
            "onnx": {
                "fast_only": onnx_fast_metrics,
                "fast_vs_slow_confirmed": onnx_vs_slow,
                "layers_agree_count": paired_onnx_layers_agree,
                "layers_agree_rate": onnx_agree_rate,
                "slow_move_exact_match_count": paired_onnx_slow_exact,
                "slow_move_exact_match_rate": (
                    round(paired_onnx_slow_exact / confirmed_count, 6)
                    if confirmed_count
                    else 0.0
                ),
            },
            "fast_modernbert_vs_onnx_move_agree_count": paired_mb_onnx_move_agree,
            "fast_modernbert_vs_onnx_move_agree_rate": (
                round(paired_mb_onnx_move_agree / len(pairs), 6) if pairs else 0.0
            ),
            "delta_modernbert_minus_onnx": {
                "layers_agree_rate": round(mb_agree_rate - onnx_agree_rate, 6),
                "fast_only_f1": round(
                    fast_metrics["f1"] - onnx_fast_metrics["f1"], 6
                ),
                "fast_only_accuracy": round(
                    fast_metrics["accuracy"] - onnx_fast_metrics["accuracy"], 6
                ),
                "fast_vs_slow_confirmed_f1": round(
                    mb_vs_slow["f1"] - onnx_vs_slow["f1"], 6
                ),
                "fast_vs_slow_confirmed_accuracy": round(
                    mb_vs_slow["accuracy"] - onnx_vs_slow["accuracy"], 6
                ),
            },
        }

    summary_path = resolved_out / "summary.json"
    summary_sha256 = write_json_atomic(summary_path, summary)
    return {
        **summary,
        "output": {
            "summary_path": str(summary_path),
            "summary_sha256": summary_sha256,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m service.live_move_check_pilot",
        description="Live public-OOD VF-01 move-preservation pilot (offline/local-only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the live VF-01 move-preservation pilot.")
    run_p.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help="Read-only public OOD distill directory under output/.",
    )
    run_p.add_argument(
        "--onnx-path",
        type=Path,
        default=None,
        help="Path to ONNX fast move classifier (default: <distill-dir>/r313-mlp-candidate.onnx).",
    )
    run_p.add_argument(
        "--public-jsonl",
        type=Path,
        default=None,
        help="Optional public OOD JSONL for sentence texts.",
    )
    run_p.add_argument(
        "--fast-classifier",
        choices=VALID_FAST_CLASSIFIERS,
        default="onnx",
        help="Primary fast move classifier ('onnx' or 'modernbert-hf'; default: 'onnx').",
    )
    run_p.add_argument(
        "--modernbert-scores",
        type=Path,
        default=None,
        help="Pre-scored ModernBERT predictions JSON (required for --fast-classifier modernbert-hf).",
    )
    run_p.add_argument(
        "--model",
        required=True,
        help="Local llama-swap model id (from $GQ_MODEL).",
    )
    run_p.add_argument(
        "--base-url",
        default=DEFAULT_GATEWAY_URL,
        help="Local loopback/RFC1918 llama-swap base URL.",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for counts-only summary.json.",
    )
    run_p.add_argument("--n-same", type=int, default=15)
    run_p.add_argument("--n-cross", type=int, default=15)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--held-out-seed", type=int, default=0)
    run_p.add_argument("--held-out-fraction", type=float, default=0.2)
    run_p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)

    score_p = sub.add_parser(
        "score-modernbert",
        help="Phase 1 (GPU): Score sampled OOD-01 pairs with ModernBertFastPathScorer.",
    )
    score_p.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help="Read-only public OOD distill directory under output/.",
    )
    score_p.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local HF ModernBERT model directory.",
    )
    score_p.add_argument(
        "--public-jsonl",
        type=Path,
        default=None,
        help="Optional public OOD JSONL for sentence texts.",
    )
    score_p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "modernbert",
        help="Output directory for predictions-only modernbert_fast_scores.json.",
    )
    score_p.add_argument("--n-same", type=int, default=15)
    score_p.add_argument("--n-cross", type=int, default=15)
    score_p.add_argument("--seed", type=int, default=42)
    score_p.add_argument("--held-out-seed", type=int, default=0)
    score_p.add_argument("--held-out-fraction", type=float, default=0.2)
    score_p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    score_p.add_argument("--precision", default=None, choices=("bf16", "fp32"))
    score_p.add_argument(
        "--operating-point",
        default="strict_5pct",
        choices=("strict_5pct", "balanced_10pct"),
    )
    return parser


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments, defaulting flag-first invocations to the ``run`` subcommand."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in ("run", "score-modernbert", "-h", "--help"):
        raw = ["run", *raw]
    return _build_parser().parse_args(raw)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cli_args(argv)
    if args.command == "run":
        result = run_pilot(
            distill_dir=args.distill_dir,
            onnx_path=args.onnx_path,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            n_same=args.n_same,
            n_cross=args.n_cross,
            seed=args.seed,
            held_out_seed=args.held_out_seed,
            held_out_fraction=args.held_out_fraction,
            timeout_s=args.timeout_s,
            fast_classifier=args.fast_classifier,
            modernbert_scores_path=args.modernbert_scores,
        )
        json.dump(result, sys.stdout, sort_keys=True, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "score-modernbert":
        result = score_modernbert(
            distill_dir=args.distill_dir,
            model_dir=args.model_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            n_same=args.n_same,
            n_cross=args.n_cross,
            seed=args.seed,
            held_out_seed=args.held_out_seed,
            held_out_fraction=args.held_out_fraction,
            device=args.device,
            precision=args.precision,
            operating_point=args.operating_point,
        )
        json.dump(result, sys.stdout, sort_keys=True, indent=2)
        sys.stdout.write("\n")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
