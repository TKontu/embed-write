"""LY-02..LY-08 + DS-01 live HTTP server slow-LLM E2E verifier.

Stdlib-only offline/local-only E2E verifier exercising the real loopback HTTP server
``service.live_analysis_server.build_live_analysis_service`` (``POST /v1/batch`` and
``GET /v1/debug``) wired to a live local ``llama-swap`` gateway.

Invariants upheld:
- I2: sentence-level ``move`` signals only.
- I4: verifies every confirmed ``Signal`` carries finite ``confidence`` in ``[0, 1]``,
  ``method_ref="slow_llm:<model>"``, ``layer="confirmed"``, and non-empty ``computed_at``.
- I6: explicitly verifies default-OFF server startup (omitting slow-LLM flags yields
  ``handler.slow_path is None``, ``handler.triage is None``, and ``0`` slow calls).
- I8 / D-197: counts-only, zero-prose output with zero aggregate quality/coherence/score
  keys and ``lint_non_directive_label`` verification on serialized output.
- I9: zero top-level ``torch``, ``transformers``, ``numpy``, or ``onnxruntime`` imports;
  local/LAN gateway URL guard via ``validate_gateway_url``; loopback ``127.0.0.1:0`` only.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
from typing import Any

from analysis.fast_path import DirtyNode
from analysis.label_store import CandidateLabelStore
from analysis.live_slow_review import (
    DEFAULT_GATEWAY_URL,
    DEFAULT_TRIAGE_CUTOFF,
    LocalGatewayClient,
    make_local_llm_slow_review_fn,
    validate_gateway_url,
)
from analysis.signals import BANNED_WORDS, Signal, lint_non_directive_label
from service.contract import node_hash
from service.live_analysis_server import (
    MAIN_REPO_ROOT,
    REPO_ROOT,
    build_live_analysis_service,
    validate_safe_out_path,
)

DEFAULT_SLOW_TIMEOUT_S = 60.0
DEFAULT_WAIT_TIMEOUT_S = 120.0
FAST_PATH_TARGET_MS = 100.0

# Newly invented 2-section / 8-sentence synthetic technical draft for live HTTP server
# slow-LLM E2E verification (zero private corpus text, zero test_half).
SYNTHETIC_SERVER_E2E_SECTIONS: tuple[dict[str, Any], ...] = (
    {
        "section_id": "sec-setup",
        "sentences": (
            {
                "node_id": "sec-setup::s0",
                "text": "Cryogenic valve actuation introduces transient pressure ripples along narrow helium manifolds.",
            },
            {
                "node_id": "sec-setup::s1",
                "text": "We define settling duration as the interval until manifold pressure stays within five pascals of baseline.",
            },
            {
                "node_id": "sec-setup::s2",
                "text": "Each actuator assembly was mounted inside an evacuated stainless chamber held at eighty kelvin.",
            },
            {
                "node_id": "sec-setup::s3",
                "text": "Piezoelectric sensors logged differential pressure waveforms at five kilohertz across ten cycles.",
            },
        ),
    },
    {
        "section_id": "sec-findings",
        "sentences": (
            {
                "node_id": "sec-findings::s0",
                "text": "Peak pressure overshoot dropped below eleven pascals once the sintered bronze diffuser was installed.",
            },
            {
                "node_id": "sec-findings::s1",
                "text": "This attenuation occurs because porous bronze dissipates acoustic energy before the sensor port.",
            },
            {
                "node_id": "sec-findings::s2",
                "text": "Compared with straight titanium tubing, the diffused manifold shortened settling duration by forty percent.",
            },
            {
                "node_id": "sec-findings::s3",
                "text": "These observations apply to gaseous helium runs and do not cover two-phase liquid flow.",
            },
        ),
    },
)

_STALE_EDIT_1_TEXT = (
    "Cryogenic valve actuation introduces brief pressure pulses along narrow helium transfer lines."
)
_STALE_EDIT_2_TEXT = (
    "Cryogenic valve actuation introduces damped pressure oscillations along insulated helium transfer lines."
)
_PROSE_GUARD_TOKENS: tuple[str, ...] = (
    "cryogenic",
    "piezoelectric",
    "sintered",
    "diffuser",
    "two-phase",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_out_path(out_path: str | Path) -> Path:
    """Validate that out_path is safe, non-symlink, and under output/ or tempdir."""
    raw_str = os.fspath(out_path)
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise ValueError("out_path must be a non-empty path")
    raw = Path(raw_str)
    try:
        raw_st = os.lstat(raw)
    except FileNotFoundError:
        raw_st = None
    if raw_st is not None and (stat.S_ISLNK(raw_st.st_mode) or not stat.S_ISREG(raw_st.st_mode)):
        raise ValueError(f"refused: out_path {out_path} is a symlink or non-regular file")

    resolved = validate_safe_out_path(raw)
    allowed_roots = (
        (REPO_ROOT / "output").resolve(),
        (MAIN_REPO_ROOT / "output").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    )
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(
            f"refused: out_path {out_path} must reside under output/ or {tempfile.gettempdir()}"
        )
    return resolved


def _write_json_atomic_0600(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically write counts-only JSON with 0o600 permissions and return SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    data = text.encode("utf-8")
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


def _make_stdlib_embed_fn(dim: int = 16):
    """Deterministic stdlib-only unit-vector embedder (zero numpy/torch imports)."""

    def _embed(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for node in nodes:
            digest = hashlib.sha256(node.text.strip().encode("utf-8")).digest()
            raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
            norm = math.sqrt(sum(v * v for v in raw))
            if norm <= 0.0 or not math.isfinite(norm):
                vec = [1.0] + [0.0] * (dim - 1)
            else:
                vec = [v / norm for v in raw]
            vectors.append(vec)
        return vectors

    _embed.model_id = "ly02-e2e-stdlib-hash"  # type: ignore[attr-defined]
    return _embed


def _make_stdlib_provisional_move_fn(
    low_confidence_node_id: str = "sec-setup::s0",
    low_confidence: float = 0.45,
    high_confidence: float = 0.85,
):
    """Provisional move classifier emitting 1 low-confidence sentence + 7 above-cutoff sentences.

    Matches the LY-03 triage budget (2 edited sections + 1 low-confidence sentence = 3 jobs,
    well within SlowPath max_pending=8 so zero jobs hit 'busy') while emitting provisional
    'other' so LY-08 DisagreementMonitor records real provisional-vs-confirmed comparisons.
    """

    def _classify(nodes: tuple[DirtyNode, ...], _embs: Any) -> tuple[Signal, ...]:
        now = _utc_now_iso()
        return tuple(
            Signal(
                node_id=node.node_id,
                level="sentence",
                kind="move",
                value="other",
                confidence=(
                    low_confidence if node.node_id == low_confidence_node_id else high_confidence
                ),
                method_ref="ly02-e2e-fast-stub",
                layer="provisional",
                computed_at=now,
            )
            for node in nodes
        )

    return _classify


def _build_batch_items(
    sections: Sequence[Mapping[str, Any]],
    *,
    overrides: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    ov = overrides or {}
    items: list[dict[str, Any]] = []
    for sec in sections:
        sec_id = str(sec["section_id"])
        for sent in sec["sentences"]:
            nid = str(sent["node_id"])
            txt = str(ov.get(nid, sent["text"]))
            items.append(
                {
                    "id": nid,
                    "section_id": sec_id,
                    "text": txt,
                    "hash": node_hash(txt),
                }
            )
    return items


def _http_post_batch(
    host: str,
    port: int,
    items: Sequence[Mapping[str, Any]],
    *,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps({"items": list(items)}).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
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


def _http_get_debug(
    host: str,
    port: int,
    *,
    timeout_s: float = 15.0,
) -> tuple[int, str, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request("GET", "/v1/debug")
        resp = conn.getresponse()
        raw_text = resp.read().decode("utf-8")
        return resp.status, raw_text, json.loads(raw_text)
    finally:
        conn.close()


def _has_banned_key(obj: Any) -> bool:
    """Return True if any JSON object key recursively contains an I8 banned aggregate word."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if any(w in kl for w in BANNED_WORDS):
                return True
            if _has_banned_key(v):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_banned_key(item) for item in obj)
    return False


def _is_valid_confirmed_move_signal(sig: Mapping[str, Any] | None, model: str) -> bool:
    if not isinstance(sig, Mapping):
        return False
    conf = sig.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return False
    if not math.isfinite(conf) or not (0.0 <= float(conf) <= 1.0):
        return False
    if sig.get("layer") != "confirmed":
        return False
    if sig.get("kind") != "move" or sig.get("level") != "sentence":
        return False
    if sig.get("method_ref") != f"slow_llm:{model}":
        return False
    computed_at = sig.get("computed_at")
    if not isinstance(computed_at, str) or not computed_at.strip():
        return False
    value = sig.get("value")
    return isinstance(value, str) and bool(value.strip())


def _wait_pending_zero(slow_path: Any, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with slow_path._lock:
            pending = int(slow_path._pending)
        if pending == 0:
            return True
        time.sleep(0.05)
    return False


def _verify_default_off_i6(batch_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify I6: omitting slow-LLM options keeps slow_path=None, triage=None, move gated OFF."""
    service, handler = build_live_analysis_service(
        embed_fn=_make_stdlib_embed_fn(),
        classify_fn=_make_stdlib_provisional_move_fn(),
        redundancy_fn=lambda _n, _e: (),
        host="127.0.0.1",
        port=0,
        enforce_gates=True,
    )
    try:
        slow_path_is_none = handler.slow_path is None
        triage_is_none = handler.triage is None
        with service:
            host, port = service.address
            status, payload = _http_post_batch(host, port, batch_items)
        emitted_kinds = {
            sig["kind"]
            for entry in payload.get("results", [])
            for sig in entry.get("result", {}).get("signals", [])
        }
        return {
            "slow_path_is_none": slow_path_is_none,
            "triage_is_none": triage_is_none,
            "http_status": status,
            "move_gated_off": "move" not in emitted_kinds,
            "slow_calls": 0,
            "passed": bool(
                slow_path_is_none
                and triage_is_none
                and status == 200
                and "move" not in emitted_kinds
            ),
        }
    finally:
        handler.shutdown()


def run_live_slow_server_e2e(
    *,
    slow_llm_url: str,
    slow_llm_model: str,
    out_path: str | Path,
    slow_triage_cutoff: float = DEFAULT_TRIAGE_CUTOFF,
    slow_timeout_s: float = DEFAULT_SLOW_TIMEOUT_S,
    wait_timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run the full LY-02..LY-08 + DS-01 live HTTP server E2E verification."""
    validated_url = validate_gateway_url(slow_llm_url)
    if not isinstance(slow_llm_model, str) or not slow_llm_model.strip():
        raise ValueError("slow_llm_model must be a non-empty string")
    model = slow_llm_model.strip()
    if isinstance(slow_triage_cutoff, bool) or not isinstance(slow_triage_cutoff, (int, float)):
        raise ValueError("slow_triage_cutoff must be a finite float in [0.0, 1.0]")
    cutoff = float(slow_triage_cutoff)
    if not math.isfinite(cutoff) or not (0.0 <= cutoff <= 1.0):
        raise ValueError("slow_triage_cutoff must be in [0.0, 1.0]")
    if isinstance(slow_timeout_s, bool) or not isinstance(slow_timeout_s, (int, float)):
        raise ValueError("slow_timeout_s must be a positive finite number")
    timeout_s = float(slow_timeout_s)
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("slow_timeout_s must be a positive finite number")
    if isinstance(wait_timeout_s, bool) or not isinstance(wait_timeout_s, (int, float)):
        raise ValueError("wait_timeout_s must be a positive finite number")
    wait_s = float(wait_timeout_s)
    if not math.isfinite(wait_s) or wait_s <= 0.0:
        raise ValueError("wait_timeout_s must be a positive finite number")

    safe_out = _validate_out_path(out_path)
    labels_path = safe_out.parent / "slow-candidate-labels.jsonl"
    if labels_path.exists() or labels_path.is_symlink():
        st = os.lstat(labels_path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refused: {labels_path} is a symlink or non-regular file")
        labels_path.unlink()

    initial_items = _build_batch_items(SYNTHETIC_SERVER_E2E_SECTIONS)
    all_node_ids = [str(it["id"]) for it in initial_items]

    # 1. Verify I6 default-OFF server before starting the opt-in slow-LLM server.
    default_off_i6 = _verify_default_off_i6(initial_items)

    # 2. Wrap LocalGatewayClient slow review function to count real HTTP calls,
    #    record latencies, and deterministically coordinate the LY-05 in-flight edit.
    client = LocalGatewayClient(
        base_url=validated_url,
        model=model,
        timeout_s=timeout_s,
    )
    base_slow_review_fn = make_local_llm_slow_review_fn(client, model_version=model)

    call_lock = threading.Lock()
    llm_call_latencies_ms: list[float] = []
    llm_error_count = 0
    stale_armed = threading.Event()
    stale_triggered = threading.Event()
    stale_in_flight = threading.Event()
    stale_release = threading.Event()

    def _counting_slow_review(text: str, context: dict[str, Any]) -> tuple[Signal, ...]:
        nonlocal llm_error_count
        if (
            stale_armed.is_set()
            and context.get("section_id") == "sec-setup"
            and not stale_triggered.is_set()
        ):
            stale_triggered.set()
            stale_in_flight.set()
            stale_release.wait(timeout=min(10.0, wait_s))
        t0 = time.perf_counter()
        try:
            res = base_slow_review_fn(text, context)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 4)
            with call_lock:
                llm_call_latencies_ms.append(elapsed)
            return res
        except Exception:
            with call_lock:
                llm_error_count += 1
            raise

    service, handler = build_live_analysis_service(
        embed_fn=_make_stdlib_embed_fn(),
        classify_fn=_make_stdlib_provisional_move_fn(),
        redundancy_fn=lambda _n, _e: (),
        host="127.0.0.1",
        port=0,
        enable_provisional_moves=True,
        enforce_gates=False,
        slow_llm_url=validated_url,
        slow_llm_model=model,
        slow_review_fn=_counting_slow_review,
        slow_triage_cutoff=cutoff,
        slow_timeout_s=timeout_s,
        candidate_labels_path=labels_path,
    )

    try:
        assert handler.slow_path is not None
        assert handler.triage is not None

        with service:
            host, port = service.address

            # 3. LY-02: initial POST /v1/batch must return fast (< 100 ms) without blocking.
            t_fast = time.perf_counter()
            init_status, _init_payload = _http_post_batch(host, port, initial_items)
            fast_path_ms = round((time.perf_counter() - t_fast) * 1000.0, 4)

            triage_call_count = int(handler.triage.call_count)
            triage_busy_count = int(handler.triage.busy_count)

            # 4. LY-03 & LY-04: wait for all 8 sentences to receive confirmed slow-layer signals.
            t_wait = time.perf_counter()
            deadline = time.monotonic() + wait_s
            confirmed_sigs: dict[str, dict[str, Any]] = {}
            while time.monotonic() < deadline:
                confirmed_sigs = {}
                for nid in all_node_ids:
                    cur = handler.current_signal(nid, "sentence", "move")
                    if cur is not None and cur.get("layer") == "confirmed":
                        confirmed_sigs[nid] = cur
                if len(confirmed_sigs) == len(all_node_ids):
                    break
                time.sleep(0.05)
            slow_completion_ms = round((time.perf_counter() - t_wait) * 1000.0, 4)
            _wait_pending_zero(handler.slow_path, min(30.0, wait_s))

            i4_all_valid = len(confirmed_sigs) == len(all_node_ids) and all(
                _is_valid_confirmed_move_signal(sig, model) for sig in confirmed_sigs.values()
            )

            with call_lock:
                calls_before_repeat = len(llm_call_latencies_ms)

            # 5. LY-04 + LY-06: repeat POST /v1/batch on unchanged text hits cache (0 extra calls)
            #    and returns confirmed signals directly in HTTP /v1/batch payload.
            t_rep = time.perf_counter()
            rep_status, rep_payload = _http_post_batch(host, port, initial_items)
            repeat_batch_ms = round((time.perf_counter() - t_rep) * 1000.0, 4)
            _wait_pending_zero(handler.slow_path, min(10.0, wait_s))
            with call_lock:
                calls_after_repeat = len(llm_call_latencies_ms)
            extra_llm_calls = calls_after_repeat - calls_before_repeat

            batch_confirmed_count = 0
            batch_i4_valid = True
            for entry in rep_payload.get("results", []):
                sigs = entry.get("result", {}).get("signals", [])
                move_sigs = [s for s in sigs if s.get("kind") == "move"]
                for s in move_sigs:
                    if s.get("layer") == "confirmed":
                        batch_confirmed_count += 1
                    if not _is_valid_confirmed_move_signal(s, model):
                        batch_i4_valid = False

            # 6. LY-05: edit sec-setup::s0 while Edit 1 review is in-flight -> stale discard.
            edit1_items = _build_batch_items(
                SYNTHETIC_SERVER_E2E_SECTIONS,
                overrides={"sec-setup::s0": _STALE_EDIT_1_TEXT},
            )
            edit2_items = _build_batch_items(
                SYNTHETIC_SERVER_E2E_SECTIONS,
                overrides={"sec-setup::s0": _STALE_EDIT_2_TEXT},
            )
            discards_before = int(handler.slow_path.discard_count)
            stale_armed.set()
            edit1_status, _ = _http_post_batch(host, port, edit1_items)
            in_flight_observed = stale_in_flight.wait(timeout=min(15.0, wait_s))
            edit2_status, _ = _http_post_batch(host, port, edit2_items)
            stale_release.set()

            stale_deadline = time.monotonic() + wait_s
            updated_revision_confirmed = False
            while time.monotonic() < stale_deadline:
                discard_now = int(handler.slow_path.discard_count)
                cur_s0 = handler.current_signal("sec-setup::s0", "sentence", "move")
                with handler.slow_path._lock:
                    pending_now = int(handler.slow_path._pending)
                if (
                    discard_now > discards_before
                    and _is_valid_confirmed_move_signal(cur_s0, model)
                    and pending_now == 0
                ):
                    updated_revision_confirmed = True
                    break
                time.sleep(0.05)
            stale_discard_count = int(handler.slow_path.discard_count)

            # 7. LY-08: GET /v1/debug exposes DisagreementMonitor with zero I8 aggregate keys.
            debug_status, debug_raw, debug_obj = _http_get_debug(host, port)
            disagreement_entries = debug_obj.get("disagreement", [])
            move_entries = [
                e for e in disagreement_entries if isinstance(e, Mapping) and e.get("kind") == "move"
            ]
            move_total = int(move_entries[0].get("total", 0)) if move_entries else 0
            move_disagreements = int(move_entries[0].get("disagreements", 0)) if move_entries else 0
            move_rate = (
                round(float(move_entries[0].get("rate", 0.0)), 6) if move_entries else 0.0
            )
            debug_i8_clean = not _has_banned_key(debug_obj) and all(
                f'"{w}"' not in debug_raw.lower() for w in BANNED_WORDS
            )

        # 8. DS-01: inspect slow-candidate-labels.jsonl permissions and records.
        labels_exists = labels_path.is_file()
        labels_mode_octal = (
            oct(stat.S_IMODE(labels_path.stat().st_mode)) if labels_exists else None
        )
        records = list(CandidateLabelStore(labels_path).iter_candidates()) if labels_exists else []
        all_slow_layer_source = bool(records) and all(
            r.get("source") == "slow_layer" for r in records
        )
        all_model_version_match = bool(records) and all(
            r.get("model_version") == model for r in records
        )
    finally:
        stale_release.set()
        handler.shutdown()

    with call_lock:
        total_llm_calls = len(llm_call_latencies_ms)
        latencies_copy = list(llm_call_latencies_ms)
        err_count = llm_error_count

    fast_path_passed = init_status == 200 and fast_path_ms < FAST_PATH_TARGET_MS
    triage_reconcile_passed = (
        triage_call_count >= 1
        and len(confirmed_sigs) == len(all_node_ids)
        and batch_confirmed_count == len(all_node_ids)
        and i4_all_valid
        and batch_i4_valid
    )
    cache_passed = (
        rep_status == 200
        and calls_before_repeat >= 1
        and extra_llm_calls == 0
    )
    staleness_passed = (
        edit1_status == 200
        and edit2_status == 200
        and in_flight_observed
        and stale_discard_count >= 1
        and updated_revision_confirmed
    )
    debug_passed = debug_status == 200 and move_total >= 1 and debug_i8_clean
    ds01_passed = (
        labels_exists
        and labels_mode_octal == "0o600"
        and len(records) >= len(all_node_ids)
        and all_slow_layer_source
        and all_model_version_match
    )

    all_checks_passed = bool(
        default_off_i6["passed"]
        and fast_path_passed
        and triage_reconcile_passed
        and cache_passed
        and staleness_passed
        and debug_passed
        and ds01_passed
        and err_count == 0
    )

    summary: dict[str, Any] = {
        "schema": "ly02-live-slow-server-e2e/1",
        "basis": "LLM-built / synthetic live-server E2E (provisional)",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "not_a_gate_verdict": True,
        "slow_llm_url": validated_url,
        "slow_llm_model": model,
        "slow_triage_cutoff": cutoff,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "synthetic_sections": len(SYNTHETIC_SERVER_E2E_SECTIONS),
        "synthetic_sentences": len(all_node_ids),
        "default_off_i6": default_off_i6,
        "fast_path_ly02": {
            "http_status": init_status,
            "fast_path_ms": fast_path_ms,
            "target_ms": FAST_PATH_TARGET_MS,
            "under_100ms": fast_path_ms < FAST_PATH_TARGET_MS,
            "passed": fast_path_passed,
        },
        "triage_reconcile_ly03_ly04": {
            "triage_call_count": triage_call_count,
            "triage_busy_count": triage_busy_count,
            "confirmed_count": len(confirmed_sigs),
            "batch_confirmed_count": batch_confirmed_count,
            "slow_completion_ms": slow_completion_ms,
            "i4_all_valid": i4_all_valid and batch_i4_valid,
            "passed": triage_reconcile_passed,
        },
        "cache_ly06": {
            "repeat_http_status": rep_status,
            "repeat_batch_ms": repeat_batch_ms,
            "calls_before_repeat": calls_before_repeat,
            "calls_after_repeat": calls_after_repeat,
            "extra_llm_calls": extra_llm_calls,
            "cache_hit_verified": cache_passed,
        },
        "staleness_ly05": {
            "edit1_http_status": edit1_status,
            "edit2_http_status": edit2_status,
            "in_flight_observed": in_flight_observed,
            "discard_count": stale_discard_count,
            "updated_revision_confirmed": updated_revision_confirmed,
            "passed": staleness_passed,
        },
        "debug_disagreement_ly08": {
            "http_status": debug_status,
            "move_total": move_total,
            "move_disagreements": move_disagreements,
            "move_disagreement_rate": move_rate,
            "i8_clean": debug_i8_clean,
            "passed": debug_passed,
        },
        "candidate_labels_ds01": {
            "file_exists": labels_exists,
            "mode_octal": labels_mode_octal,
            "record_count": len(records),
            "all_slow_layer_source": all_slow_layer_source,
            "all_model_version_match": all_model_version_match,
            "passed": ds01_passed,
        },
        "llm_calls": {
            "total_calls": total_llm_calls,
            "latencies_ms": latencies_copy,
            "error_count": err_count,
        },
        "hygiene": {
            "i8_d197_clean": True,
            "zero_prose": True,
        },
        "all_checks_passed": all_checks_passed,
        "computed_at": _utc_now_iso(),
    }

    # Final I8 / D-197 and zero-prose self-check before writing to disk.
    blob = json.dumps(summary, sort_keys=True, ensure_ascii=False, allow_nan=False)
    lint_non_directive_label(blob)
    lowered = blob.lower()
    for banned in BANNED_WORDS:
        if banned in lowered:
            raise RuntimeError(f"I8 violation: banned word {banned!r} in summary")
    for tok in _PROSE_GUARD_TOKENS:
        if tok in lowered:
            raise RuntimeError(f"Zero-prose violation: synthetic token {tok!r} in summary")

    digest = _write_json_atomic_0600(safe_out, summary)
    return {
        "out_path": str(safe_out),
        "summary_sha256": digest,
        "summary": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_slow_server_e2e",
        description="Run live HTTP server slow-LLM E2E verification (LY-02..LY-08, DS-01).",
    )
    parser.add_argument(
        "--slow-llm-url",
        default=DEFAULT_GATEWAY_URL,
        help=f"Local/LAN OpenAI-compatible gateway URL (default: {DEFAULT_GATEWAY_URL})",
    )
    parser.add_argument(
        "--slow-llm-model",
        required=True,
        help="Model identifier on the local gateway (use $GQ_MODEL inside a gq lease)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination counts-only summary.json path under output/ or tempdir",
    )
    parser.add_argument(
        "--slow-triage-cutoff",
        type=float,
        default=DEFAULT_TRIAGE_CUTOFF,
        help=f"LY-03 triage confidence cutoff in [0.0, 1.0] (default: {DEFAULT_TRIAGE_CUTOFF})",
    )
    parser.add_argument(
        "--slow-timeout-s",
        type=float,
        default=DEFAULT_SLOW_TIMEOUT_S,
        help=f"Per-request timeout for slow-LLM HTTP calls in seconds (default: {DEFAULT_SLOW_TIMEOUT_S})",
    )
    parser.add_argument(
        "--wait-timeout-s",
        type=float,
        default=DEFAULT_WAIT_TIMEOUT_S,
        help=f"Maximum wait timeout for background reconciliation in seconds (default: {DEFAULT_WAIT_TIMEOUT_S})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = run_live_slow_server_e2e(
        slow_llm_url=args.slow_llm_url,
        slow_llm_model=args.slow_llm_model,
        out_path=args.out,
        slow_triage_cutoff=args.slow_triage_cutoff,
        slow_timeout_s=args.slow_timeout_s,
        wait_timeout_s=args.wait_timeout_s,
    )
    summary = result["summary"]
    out_line = {
        "out_path": result["out_path"],
        "summary_sha256": result["summary_sha256"],
        "all_checks_passed": summary["all_checks_passed"],
        "fast_path_ms": summary["fast_path_ly02"]["fast_path_ms"],
        "slow_completion_ms": summary["triage_reconcile_ly03_ly04"]["slow_completion_ms"],
        "total_llm_calls": summary["llm_calls"]["total_calls"],
        "discard_count": summary["staleness_ly05"]["discard_count"],
        "candidate_records": summary["candidate_labels_ds01"]["record_count"],
    }
    sys.stdout.write(json.dumps(out_line, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0 if summary["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
