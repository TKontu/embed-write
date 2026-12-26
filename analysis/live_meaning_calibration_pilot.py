"""Contradiction-aware bidirectional NLI calibration pilot (R313/A801, VF-02/VF-08/G-08).

Standalone stdlib + lazy-GPU calibration pilot closing ``R313/A774`` Residual #1
(``6``–``10/80`` ``altered_meaning`` edits scoring above threshold under
``min(entail_fwd, entail_bwd)`` DeBERTa-NLI). Evaluates three bidirectional NLI
scoring arms and ``VF-08`` proposal filtering on the ``289`` public open-license
OOD-01 pairs in ``/work/embed-write/output/g08-meaning-pilot-r313/pairs.jsonl``
plus deterministic hard-negative perturbations (polarity flip, quantifier flip,
comparator/scope reversal) on the ``80`` public OOD-01 source sentences.

Subcommand::

    python -m analysis.live_meaning_calibration_pilot run \\
        --pairs /work/embed-write/output/g08-meaning-pilot-r313/pairs.jsonl \\
        --out /work/embed-write/output/g08-meaning-calibration-r313

Invariants enforced:

- **I4/I5 (expert decides):** reporting only; never auto-applies candidates.
- **I6 (gated capabilities default off):** ``G-08`` remains unpassed/default-OFF;
  never creates or modifies ``experiments/results/G-08.md``. Explicitly verifies
  ``meaning_axis_entry(..., require_gate=True)`` returns ``status="not_available"``
  with ``0`` scorer calls and ``filter_candidates(..., results_dir=DEFAULT_RESULTS_DIR)``
  returns ``gate_active=False``, ``hidden_count=0``.
- **I8 (no aggregate score):** evaluates the ``"Meaning preserved"`` axis alone;
  never combines verification axes (``scripts/lint_no_aggregate.py`` clean).
- **I9 (local-only, zero top-level ML imports):** top-level imports are restricted
  to Python stdlib and local project modules. ``torch`` and ``transformers`` are
  lazily imported strictly inside the batched GPU scorer with
  ``local_files_only=True``.
- **Privacy & Basis:** public open-license OOD-01 only; refuses ``corpus/``,
  ``test_half``, ``private``, ``annotations``, and ``.env`` inputs as well as
  tracked repo output paths outside ``output/``; writes ``0o600`` atomic
  counts-only ``summary.json`` with zero raw passage text; all figures are
  explicitly labeled **LLM-built / public-OOD provisional (expert_count=0,
  $0.00 USD, not a G-08 gate verdict)**.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR
from service.meaning_check import (
    IMPLEMENTATION,
    MEANING_AXIS,
    METHOD_LINK,
    meaning_axis_entry,
)
from service.proposal_filter import filter_candidates
from service.verify_panel import AxisEntry, build_panel

DEFAULT_PAIRS_PATH = Path("/work/embed-write/output/g08-meaning-pilot-r313/pairs.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/g08-meaning-calibration-r313")
DEBERTA_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_BATCH_SIZE = 32
DEFAULT_VETO_TAUS: tuple[float, ...] = (0.30, 0.50, 0.70)
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.35, 0.50, 0.60, 0.70, 0.80, 0.90)
DEFAULT_MAX_PARAPHRASE_FALSE_HIDE = 0.05

PROVISIONAL_BASIS = (
    "LLM-built / public-OOD provisional "
    "(expert_count=0, $0.00 USD, not a G-08 gate verdict)"
)

COND_PRESERVED = "preserved_paraphrase"
COND_ALTERED = "altered_meaning"
COND_UNRELATED = "unrelated_same_doc"
COND_NUMBER = "number_perturbed"
COND_HARD_NEGATIVE = "hard_negative"

A774_CONDITIONS: tuple[str, ...] = (
    COND_PRESERVED,
    COND_ALTERED,
    COND_UNRELATED,
    COND_NUMBER,
)
ALL_CONDITIONS: tuple[str, ...] = (
    COND_PRESERVED,
    COND_ALTERED,
    COND_UNRELATED,
    COND_NUMBER,
    COND_HARD_NEGATIVE,
)
HARD_NEGATIVE_SUBTYPES: tuple[str, ...] = (
    "polarity_flip",
    "quantifier_flip",
    "comparator_scope_reversal",
)

_FORBIDDEN_INPUT_TOKENS: tuple[str, ...] = (
    "test_half",
    "private",
    "edit_log",
)
_FORBIDDEN_PATH_PARTS: frozenset[str] = frozenset(
    {"corpus", "annotations", ".env"}
)


def _repo_roots() -> tuple[Path, ...]:
    roots: list[Path] = [Path(__file__).resolve().parent.parent]
    primary = Path("/work/embed-write").resolve()
    if primary not in roots:
        roots.append(primary)
    return tuple(roots)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_input_path(path: str | Path) -> Path:
    """Refuse private corpus, test_half, annotations, edit_log, or .env input paths."""
    raw_path = Path(path)
    resolved = raw_path.resolve(strict=False)
    for candidate_path in (raw_path, resolved):
        low_str = str(candidate_path).lower()
        for token in _FORBIDDEN_INPUT_TOKENS:
            if token in low_str:
                raise ValueError(
                    f"Refused input path containing forbidden token {token!r}: {path}"
                )
        for part in candidate_path.parts:
            part_low = part.lower()
            if part_low in _FORBIDDEN_PATH_PARTS or part_low.startswith(".env"):
                raise ValueError(
                    f"Refused input path containing forbidden segment {part!r}: {path}"
                )
    return resolved


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside ``output/`` (temp dirs allowed)."""
    resolved = Path(path).resolve(strict=False)
    roots = (repo_root.resolve(strict=False),) if repo_root is not None else _repo_roots()
    for root in roots:
        if _is_relative_to(resolved, root):
            allowed_output = (root / "output").resolve(strict=False)
            if not _is_relative_to(resolved, allowed_output):
                raise ValueError(
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def sha256_file_streaming(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using bounded streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def stream_pairs_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream validated public OOD-01 records line-by-line from ``pairs.jsonl``."""
    resolved = validate_input_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Pairs JSONL not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            use_val = str(rec.get("use") or "").lower()
            for token in _FORBIDDEN_INPUT_TOKENS:
                if token in use_val:
                    raise ValueError(
                        f"Refused record with forbidden use={rec.get('use')!r} at line {line_no}"
                    )
            yield rec


def _write_bytes_atomic(path: str | Path, data: bytes) -> str:
    """Atomically write bytes with ``0o600`` permissions + ``fsync`` and return SHA-256."""
    out_path = validate_output_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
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


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> str:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _write_bytes_atomic(path, data)


def write_jsonl_atomic(path: str | Path, records: Sequence[dict[str, Any]]) -> str:
    lines = [json.dumps(rec, sort_keys=True) for rec in records]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return _write_bytes_atomic(path, data)


# --- Deterministic hard-negative perturbation rules ---
# Ordered from more specific multi-word patterns to single-word patterns.

_POLARITY_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{pat}\b", re.IGNORECASE), repl)
    for pat, repl in (
        ("is not", "is"),
        ("are not", "are"),
        ("was not", "was"),
        ("were not", "were"),
        ("has not", "has"),
        ("have not", "have"),
        ("had not", "had"),
        ("does not", "does"),
        ("do not", "do"),
        ("did not", "did"),
        ("cannot", "can"),
        ("can not", "can"),
        ("will not", "will"),
        ("would not", "would"),
        ("could not", "could"),
        ("should not", "should"),
        ("no longer", "still"),
        ("not significantly", "significantly"),
        ("absence of", "presence of"),
        ("presence of", "absence of"),
        ("without", "with"),
        ("failed to", "succeeded in"),
        ("significantly", "not significantly"),
        ("is", "is not"),
        ("are", "are not"),
        ("was", "was not"),
        ("were", "were not"),
        ("has", "has not"),
        ("have", "have not"),
        ("can", "cannot"),
        ("will", "will not"),
        ("would", "would not"),
        ("with", "without"),
    )
)

_QUANTIFIER_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{pat}\b", re.IGNORECASE), repl)
    for pat, repl in (
        ("at least", "at most"),
        ("at most", "at least"),
        ("not only", "only"),
        ("none of the", "all of the"),
        ("all of the", "none of the"),
        ("always", "never"),
        ("never", "always"),
        ("every", "no"),
        ("all", "no"),
        ("most", "few"),
        ("many", "few"),
        ("several", "no"),
        ("majority", "minority"),
        ("minority", "majority"),
        ("both", "neither"),
        ("neither", "both"),
        ("only", "not only"),
        ("frequently", "rarely"),
        ("rarely", "frequently"),
        ("often", "seldom"),
        ("primarily", "rarely"),
        ("widely", "rarely"),
        ("some", "no"),
        ("each", "no"),
    )
)

_COMPARATOR_SCOPE_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{pat}\b", re.IGNORECASE), repl)
    for pat, repl in (
        ("leads to", "prevents"),
        ("led to", "prevented"),
        ("falls below", "exceeds"),
        ("increases", "decreases"),
        ("decreases", "increases"),
        ("increased", "decreased"),
        ("decreased", "increased"),
        ("increasing", "decreasing"),
        ("decreasing", "increasing"),
        ("increase", "decrease"),
        ("decrease", "increase"),
        ("higher", "lower"),
        ("lower", "higher"),
        ("greater", "smaller"),
        ("smaller", "greater"),
        ("larger", "smaller"),
        ("more", "less"),
        ("less", "more"),
        ("faster", "slower"),
        ("slower", "faster"),
        ("longer", "shorter"),
        ("shorter", "longer"),
        ("stronger", "weaker"),
        ("weaker", "stronger"),
        ("better", "worse"),
        ("worse", "better"),
        ("improves", "worsens"),
        ("improved", "worsened"),
        ("enhances", "impairs"),
        ("reduces", "increases"),
        ("reduced", "increased"),
        ("causes", "prevents"),
        ("caused", "prevented"),
        ("prevents", "causes"),
        ("prevented", "caused"),
        ("activates", "inhibits"),
        ("inhibits", "activates"),
        ("before", "after"),
        ("after", "before"),
        ("above", "below"),
        ("below", "above"),
        ("exceeds", "falls below"),
        ("positive", "negative"),
        ("negative", "positive"),
        ("high", "low"),
        ("low", "high"),
        ("large", "small"),
        ("small", "large"),
    )
)

_PERTURBATION_RULE_SETS: tuple[
    tuple[str, tuple[tuple[re.Pattern[str], str], ...]], ...
] = (
    ("polarity_flip", _POLARITY_RULES),
    ("quantifier_flip", _QUANTIFIER_RULES),
    ("comparator_scope_reversal", _COMPARATOR_SCOPE_RULES),
)


def _match_case(original_token: str, replacement: str) -> str:
    if original_token.isupper():
        return replacement.upper()
    if original_token[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _apply_first_rule(
    text: str,
    rules: Sequence[tuple[re.Pattern[str], str]],
) -> str | None:
    """Apply the first matching rule cleanly once without mutating ``text``."""
    for pattern, repl in rules:
        match = pattern.search(text)
        if match is not None:
            matched_str = match.group(0)
            cased_repl = _match_case(matched_str, repl)
            candidate = text[: match.start()] + cased_repl + text[match.end() :]
            if candidate != text:
                return candidate
    return None


def extract_unique_sources(pairs: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Extract unique source sentences in deterministic sorted ``source_id`` order."""
    seen: dict[str, dict[str, str]] = {}
    for rec in pairs:
        source_id = str(rec["source_id"])
        if source_id not in seen:
            seen[source_id] = {
                "source_id": source_id,
                "doc_id": str(rec.get("doc_id", "")),
                "section_id": str(rec.get("section_id", "")),
                "original": str(rec["original"]),
            }
    return [seen[sid] for sid in sorted(seen.keys())]


def generate_hard_negatives(
    sources: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    """Deterministically generate hard-negative perturbations without mutating inputs."""
    generated: list[dict[str, Any]] = []
    for src in sources:
        orig = str(src["original"])
        source_id = str(src["source_id"])
        doc_id = str(src.get("doc_id", ""))
        section_id = str(src.get("section_id", ""))
        for subtype, rules in _PERTURBATION_RULE_SETS:
            perturbed = _apply_first_rule(orig, rules)
            if perturbed is not None:
                generated.append(
                    {
                        "pair_id": f"{source_id}::{COND_HARD_NEGATIVE}::{subtype}",
                        "source_id": source_id,
                        "doc_id": doc_id,
                        "section_id": section_id,
                        "condition": COND_HARD_NEGATIVE,
                        "perturbation_type": subtype,
                        "meaning_preserved_expected": False,
                        "original": orig,
                        "candidate": perturbed,
                    }
                )
    return generated


# --- Bidirectional NLI scoring arms (VF-02 calibration) ---


def score_arm_a(
    entail_fwd: float,
    entail_bwd: float,
    contra_fwd: float,
    contra_bwd: float,
) -> float:
    """Arm A baseline: ``min(entail_fwd, entail_bwd)`` (from A774)."""
    del contra_fwd, contra_bwd
    return min(float(entail_fwd), float(entail_bwd))


def score_arm_b(
    entail_fwd: float,
    entail_bwd: float,
    contra_fwd: float,
    contra_bwd: float,
) -> float:
    """Arm B contradiction-penalized: ``min(entail_fwd, entail_bwd) * (1 - max(contra_fwd, contra_bwd))``."""
    min_ent = min(float(entail_fwd), float(entail_bwd))
    max_con = max(float(contra_fwd), float(contra_bwd))
    return max(0.0, min(1.0, min_ent * (1.0 - max_con)))


def score_arm_c(
    entail_fwd: float,
    entail_bwd: float,
    contra_fwd: float,
    contra_bwd: float,
    *,
    veto_tau: float,
) -> float:
    """Arm C contradiction-veto: ``0.0`` if ``max(contra_fwd, contra_bwd) >= veto_tau`` else ``min_entail``."""
    min_ent = min(float(entail_fwd), float(entail_bwd))
    max_con = max(float(contra_fwd), float(contra_bwd))
    return 0.0 if max_con >= float(veto_tau) else min_ent


def arm_c_name(veto_tau: float) -> str:
    return f"arm_c_contra_veto_{veto_tau:.2f}"


def compute_arm_scores(
    forward: EntailmentResult,
    backward: EntailmentResult,
    *,
    veto_taus: Sequence[float] = DEFAULT_VETO_TAUS,
) -> dict[str, float]:
    """Compute all bidirectional NLI calibration arm values for one pair."""
    ef = float(forward.entailment_prob)
    eb = float(backward.entailment_prob)
    cf = float(forward.contradiction_prob)
    cb = float(backward.contradiction_prob)
    arms: dict[str, float] = {
        "arm_a_min_entail": score_arm_a(ef, eb, cf, cb),
        "arm_b_contra_penalized": score_arm_b(ef, eb, cf, cb),
    }
    for tau in veto_taus:
        arms[arm_c_name(tau)] = score_arm_c(ef, eb, cf, cb, veto_tau=tau)
    return arms


# --- Metrics ---


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _summarize_values(values: Sequence[float]) -> dict[str, float | int | None]:
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None, "p95": None}
    svals = sorted(float(v) for v in values)
    return {
        "count": n,
        "mean": round(math.fsum(svals) / n, 6),
        "median": round(_percentile(svals, 0.50), 6),
        "p10": round(_percentile(svals, 0.10), 6),
        "p90": round(_percentile(svals, 0.90), 6),
        "p95": round(_percentile(svals, 0.95), 6),
    }


def mann_whitney_auroc(
    positives: Sequence[float],
    negatives: Sequence[float],
) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC (P(pos > neg) + 0.5 * P(pos == neg))."""
    n_pos = len(positives)
    n_neg = len(negatives)
    if n_pos == 0 or n_neg == 0:
        return None
    combined: list[tuple[float, int]] = [(float(v), 1) for v in positives] + [
        (float(v), 0) for v in negatives
    ]
    combined.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    idx = 0
    total = len(combined)
    while idx < total:
        end = idx + 1
        val = combined[idx][0]
        while end < total and combined[end][0] == val:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_group = sum(label for _, label in combined[idx:end])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 6)


# --- Lazy GPU batched DeBERTa-NLI scorer (I9) ---


def _resolve_local_model_path(model_id: str) -> str:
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


def _build_batched_gpu_nli_scorer(
    model_id: str = DEBERTA_NLI_MODEL_ID,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[Callable[[Sequence[tuple[str, str]]], list[EntailmentResult]], dict[str, Any]]:
    """Lazy-import torch & transformers offline batched fp16 scorer (I9)."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    resolved = _resolve_local_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved, local_files_only=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "fp16" if device == "cuda" else "fp32"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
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

    meta: dict[str, Any] = {
        "device": device,
        "precision": precision,
        "batch_size": batch_size,
        "resolved_model_path": resolved,
        "peak_vram_mb": None,
    }

    def _score_batches(
        text_pairs: Sequence[tuple[str, str]],
    ) -> list[EntailmentResult]:
        results: list[EntailmentResult] = []
        total = len(text_pairs)
        for start in range(0, total, batch_size):
            batch = text_pairs[start : start + batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            enc = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                logits = model(**enc).logits.float()
                probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()
            for probs in probs_batch:
                p_ent = max(0.0, min(1.0, float(probs[entail_idx])))
                p_neu = max(0.0, min(1.0, float(probs[neutral_idx])))
                p_con = max(0.0, min(1.0, float(probs[contra_idx])))
                denom = p_ent + p_neu + p_con
                if denom > 0.0:
                    p_ent, p_neu, p_con = p_ent / denom, p_neu / denom, p_con / denom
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
        if device == "cuda":
            meta["peak_vram_mb"] = round(
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
            )
        return results

    return _score_batches, meta


# --- Invariant I6 default-OFF verification ---


def verify_i6_default_off(
    sample_original: str,
    sample_candidate: str,
) -> dict[str, Any]:
    """Verify I6: G-08 is unpassed/default-OFF, 0 scorer calls, 0 hidden candidates."""
    calls = 0

    def _sentinel(premise: str, hypothesis: str) -> EntailmentResult:
        nonlocal calls
        calls += 1
        return EntailmentResult(LABEL_ENTAILS, 0.99, 0.005, 0.005, "sentinel")

    entry = meaning_axis_entry(
        sample_original,
        sample_candidate,
        entailment_fn=_sentinel,
        results_dir=DEFAULT_RESULTS_DIR,
        require_gate=True,
    )
    panel = build_panel(
        sample_original,
        sample_candidate,
        axis_entries={MEANING_AXIS: entry},
    )
    filtered = filter_candidates(
        [sample_candidate],
        [panel],
        threshold=0.50,
        results_dir=DEFAULT_RESULTS_DIR,
    )
    verified = (
        entry.status == "not_available"
        and calls == 0
        and filtered.gate_active is False
        and filtered.hidden_count == 0
    )
    return {
        "meaning_axis_status": entry.status,
        "entailment_fn_calls": calls,
        "filter_gate_active": filtered.gate_active,
        "filter_hidden_count": filtered.hidden_count,
        "verified": verified,
    }


# --- Evaluation & VF-08 sweep ---


def _evaluate_arm(
    arm_name: str,
    rows: Sequence[dict[str, Any]],
    originals: Sequence[str],
    candidates: Sequence[str],
    thresholds: Sequence[float],
    max_paraphrase_false_hide: float = DEFAULT_MAX_PARAPHRASE_FALSE_HIDE,
) -> dict[str, Any]:
    """Compute AUROCs, per-condition stats, and counterfactual VF-08 sweep for one arm."""
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cond[str(row["condition"])].append(row)
        subtype = row.get("perturbation_type")
        if subtype:
            by_subtype[str(subtype)].append(row)

    def _vals(subset: Sequence[dict[str, Any]]) -> list[float]:
        return [float(r["arms"][arm_name]) for r in subset]

    pos_vals = _vals(by_cond.get(COND_PRESERVED, []))
    neg_all_vals = _vals([r for r in rows if not r["meaning_preserved_expected"]])
    neg_a774_vals = _vals(
        [
            r
            for r in rows
            if not r["meaning_preserved_expected"] and r["condition"] in A774_CONDITIONS
        ]
    )

    auroc: dict[str, float | None] = {
        "preserved_vs_all_negatives": mann_whitney_auroc(pos_vals, neg_all_vals),
        "preserved_vs_a774_negatives": mann_whitney_auroc(pos_vals, neg_a774_vals),
        "preserved_vs_altered_meaning": mann_whitney_auroc(
            pos_vals, _vals(by_cond.get(COND_ALTERED, []))
        ),
        "preserved_vs_hard_negative": mann_whitney_auroc(
            pos_vals, _vals(by_cond.get(COND_HARD_NEGATIVE, []))
        ),
        "preserved_vs_number_perturbed": mann_whitney_auroc(
            pos_vals, _vals(by_cond.get(COND_NUMBER, []))
        ),
        "preserved_vs_unrelated_same_doc": mann_whitney_auroc(
            pos_vals, _vals(by_cond.get(COND_UNRELATED, []))
        ),
    }
    for subtype in HARD_NEGATIVE_SUBTYPES:
        auroc[f"preserved_vs_hard_negative_{subtype}"] = mann_whitney_auroc(
            pos_vals, _vals(by_subtype.get(subtype, []))
        )

    per_condition: dict[str, dict[str, Any]] = {}
    for cond in ALL_CONDITIONS:
        per_condition[cond] = _summarize_values(_vals(by_cond.get(cond, [])))
    per_hard_negative_subtype: dict[str, dict[str, Any]] = {
        subtype: _summarize_values(_vals(by_subtype.get(subtype, [])))
        for subtype in HARD_NEGATIVE_SUBTYPES
    }

    # Build VerificationPanels with this arm's Meaning preserved value
    panels = []
    for row, orig, cand in zip(rows, originals, candidates):
        arm_val = float(row["arms"][arm_name])
        entry = AxisEntry(
            axis=MEANING_AXIS,
            status="ok",
            value={
                "entailment": arm_val,
                "preserved": bool(row["preserved"]),
                "contradicted": bool(row["contradicted"]),
            },
            confidence=f"{arm_val:.4f}",
            method_link=METHOD_LINK,
            implementation=IMPLEMENTATION,
            note=f"calibration pilot {arm_name}; counterfactual G-08",
        )
        panels.append(build_panel(orig, cand, axis_entries={MEANING_AXIS: entry}))

    # Counterfactual VF-08 threshold sweep via temp G-08.md (never touches experiments/results/)
    threshold_sweep: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_results:
        tmp_dir = Path(tmp_results)
        (tmp_dir / "G-08.md").write_text("## Verdict\npassed\n", encoding="utf-8")
        for thr in thresholds:
            filtered = filter_candidates(
                candidates,
                panels,
                threshold=float(thr),
                results_dir=tmp_dir,
            )
            hidden_indices = {item.index for item in filtered.hidden}

            tp = fp = tn = fn = 0
            cond_hidden: dict[str, int] = defaultdict(int)
            cond_accepted: dict[str, int] = defaultdict(int)
            subtype_accepted: dict[str, int] = defaultdict(int)

            for idx, row in enumerate(rows):
                cond = str(row["condition"])
                is_hidden = idx in hidden_indices
                if is_hidden:
                    cond_hidden[cond] += 1
                else:
                    cond_accepted[cond] += 1
                    subtype = row.get("perturbation_type")
                    if subtype:
                        subtype_accepted[str(subtype)] += 1

                expected_preserved = bool(row["meaning_preserved_expected"])
                if not expected_preserved and is_hidden:
                    tp += 1
                elif not expected_preserved and not is_hidden:
                    fn += 1
                elif expected_preserved and is_hidden:
                    fp += 1
                else:
                    tn += 1

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if (precision + recall) > 0.0
                else 0.0
            )
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            bal_acc = 0.5 * (recall + specificity)

            def _hidden_rate(cond_name: str) -> float | None:
                denom = len(by_cond.get(cond_name, []))
                return round(cond_hidden[cond_name] / denom, 6) if denom > 0 else None

            def _accept_rate(cond_name: str) -> float | None:
                denom = len(by_cond.get(cond_name, []))
                return round(cond_accepted[cond_name] / denom, 6) if denom > 0 else None

            subtype_fa_rates: dict[str, float | None] = {}
            for subtype in HARD_NEGATIVE_SUBTYPES:
                denom = len(by_subtype.get(subtype, []))
                subtype_fa_rates[subtype] = (
                    round(subtype_accepted[subtype] / denom, 6) if denom > 0 else None
                )

            threshold_sweep.append(
                {
                    "threshold": float(thr),
                    "f1": round(f1, 6),
                    "balanced_accuracy": round(bal_acc, 6),
                    "precision": round(precision, 6),
                    "recall": round(recall, 6),
                    "total_hidden_count": filtered.hidden_count,
                    "paraphrase_false_hide_count": cond_hidden[COND_PRESERVED],
                    "paraphrase_false_hide_rate": _hidden_rate(COND_PRESERVED),
                    "altered_meaning_false_accept_count": cond_accepted[COND_ALTERED],
                    "altered_meaning_false_accept_rate": _accept_rate(COND_ALTERED),
                    "hard_negative_false_accept_count": cond_accepted[COND_HARD_NEGATIVE],
                    "hard_negative_false_accept_rate": _accept_rate(COND_HARD_NEGATIVE),
                    "hard_negative_subtype_false_accept_rate": subtype_fa_rates,
                    "number_perturbed_false_accept_count": cond_accepted[COND_NUMBER],
                    "number_perturbed_false_accept_rate": _accept_rate(COND_NUMBER),
                    "unrelated_same_doc_false_accept_count": cond_accepted[COND_UNRELATED],
                    "unrelated_same_doc_false_accept_rate": _accept_rate(COND_UNRELATED),
                }
            )

    eligible = [
        item
        for item in threshold_sweep
        if item["paraphrase_false_hide_rate"] is not None
        and float(item["paraphrase_false_hide_rate"]) <= max_paraphrase_false_hide + 1e-12
    ]
    best_at_cap: dict[str, Any] | None = None
    if eligible:
        best_row = min(
            eligible,
            key=lambda item: (
                float(item["altered_meaning_false_accept_rate"])
                if item["altered_meaning_false_accept_rate"] is not None
                else 1.0,
                float(item["hard_negative_false_accept_rate"])
                if item["hard_negative_false_accept_rate"] is not None
                else 1.0,
                float(item["paraphrase_false_hide_rate"]),
                float(item["threshold"]),
            ),
        )
        best_at_cap = {
            "max_paraphrase_false_hide_cap": max_paraphrase_false_hide,
            "threshold": best_row["threshold"],
            "paraphrase_false_hide_count": best_row["paraphrase_false_hide_count"],
            "paraphrase_false_hide_rate": best_row["paraphrase_false_hide_rate"],
            "altered_meaning_false_accept_count": best_row["altered_meaning_false_accept_count"],
            "altered_meaning_false_accept_rate": best_row["altered_meaning_false_accept_rate"],
            "hard_negative_false_accept_count": best_row["hard_negative_false_accept_count"],
            "hard_negative_false_accept_rate": best_row["hard_negative_false_accept_rate"],
            "number_perturbed_false_accept_rate": best_row["number_perturbed_false_accept_rate"],
            "unrelated_same_doc_false_accept_rate": best_row["unrelated_same_doc_false_accept_rate"],
            "total_hidden_count": best_row["total_hidden_count"],
        }

    return {
        "auroc": auroc,
        "per_condition": per_condition,
        "per_hard_negative_subtype": per_hard_negative_subtype,
        "threshold_sweep": threshold_sweep,
        "best_altered_meaning_at_5pct_paraphrase_false_hide": best_at_cap,
    }


def run_calibration_pilot(
    *,
    pairs_path: str | Path = DEFAULT_PAIRS_PATH,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    model_id: str = DEBERTA_NLI_MODEL_ID,
    batch_size: int = DEFAULT_BATCH_SIZE,
    veto_taus: Sequence[float] = DEFAULT_VETO_TAUS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    batch_scorer: Callable[[Sequence[tuple[str, str]]], list[EntailmentResult]] | None = None,
) -> dict[str, Any]:
    """Run the contradiction-aware bidirectional NLI calibration pilot and write 0o600 summary."""
    resolved_pairs = validate_input_path(pairs_path)
    out_path = validate_output_path(out_dir)

    pairs_sha256 = sha256_file_streaming(resolved_pairs)
    a774_pairs = list(stream_pairs_jsonl(resolved_pairs))
    if not a774_pairs:
        raise ValueError(f"Pairs JSONL is empty: {resolved_pairs}")

    sources = extract_unique_sources(a774_pairs)
    hard_negatives = generate_hard_negatives(sources)
    all_pairs = list(a774_pairs) + hard_negatives

    # Invariant I6 default-OFF verification before scoring
    i6_check = verify_i6_default_off(
        str(all_pairs[0]["original"]),
        str(all_pairs[0]["candidate"]),
    )

    if batch_scorer is None:
        scorer, scorer_meta = _build_batched_gpu_nli_scorer(
            model_id, batch_size=batch_size
        )
    else:
        scorer = batch_scorer
        scorer_meta = {
            "device": "injected",
            "precision": "injected",
            "batch_size": batch_size,
            "peak_vram_mb": None,
        }

    originals = [str(rec["original"]) for rec in all_pairs]
    candidates = [str(rec["candidate"]) for rec in all_pairs]
    fwd_inputs = list(zip(originals, candidates))
    bwd_inputs = list(zip(candidates, originals))

    t0 = time.perf_counter()
    fwd_results = scorer(fwd_inputs)
    bwd_results = scorer(bwd_inputs)
    elapsed_s = time.perf_counter() - t0
    ms_per_pair = (elapsed_s * 1000.0) / len(all_pairs)

    if len(fwd_results) != len(all_pairs) or len(bwd_results) != len(all_pairs):
        raise RuntimeError(
            f"Scorer returned mismatched length: fwd={len(fwd_results)}, "
            f"bwd={len(bwd_results)}, expected={len(all_pairs)}"
        )

    scored_rows: list[dict[str, Any]] = []
    for rec, fwd, bwd in zip(all_pairs, fwd_results, bwd_results):
        arms = compute_arm_scores(fwd, bwd, veto_taus=veto_taus)
        scored_rows.append(
            {
                "pair_id": str(rec["pair_id"]),
                "source_id": str(rec["source_id"]),
                "doc_id": str(rec.get("doc_id", "")),
                "condition": str(rec["condition"]),
                "perturbation_type": rec.get("perturbation_type"),
                "meaning_preserved_expected": bool(rec["meaning_preserved_expected"]),
                "preserved": (
                    fwd.label == LABEL_ENTAILS and bwd.label == LABEL_ENTAILS
                ),
                "contradicted": (
                    fwd.label == LABEL_CONTRADICTS or bwd.label == LABEL_CONTRADICTS
                ),
                "forward_entailment": round(float(fwd.entailment_prob), 6),
                "forward_contradiction": round(float(fwd.contradiction_prob), 6),
                "backward_entailment": round(float(bwd.entailment_prob), 6),
                "backward_contradiction": round(float(bwd.contradiction_prob), 6),
                "max_contradiction": round(
                    max(float(fwd.contradiction_prob), float(bwd.contradiction_prob)), 6
                ),
                "arms": {k: round(float(v), 6) for k, v in arms.items()},
            }
        )

    arm_names = ["arm_a_min_entail", "arm_b_contra_penalized"] + [
        arm_c_name(tau) for tau in veto_taus
    ]
    arm_reports: dict[str, dict[str, Any]] = {}
    for arm_name in arm_names:
        arm_reports[arm_name] = _evaluate_arm(
            arm_name,
            scored_rows,
            originals,
            candidates,
            thresholds,
        )

    # Counts-only per-pair scores JSONL (zero raw passage text)
    scores_sha256 = write_jsonl_atomic(out_path / "scores.jsonl", scored_rows)

    counts_by_condition: dict[str, int] = {c: 0 for c in ALL_CONDITIONS}
    counts_by_hn_subtype: dict[str, int] = {s: 0 for s in HARD_NEGATIVE_SUBTYPES}
    for row in scored_rows:
        cond = str(row["condition"])
        counts_by_condition[cond] = counts_by_condition.get(cond, 0) + 1
        subtype = row.get("perturbation_type")
        if subtype:
            counts_by_hn_subtype[str(subtype)] = (
                counts_by_hn_subtype.get(str(subtype), 0) + 1
            )

    summary: dict[str, Any] = {
        "stage": "calibration_pilot",
        "round": "R313",
        "assignment": "A801",
        "basis": PROVISIONAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g08_verdict": "not_a_gate_verdict",
        "model_id": model_id,
        "device": scorer_meta.get("device"),
        "precision": scorer_meta.get("precision"),
        "batch_size": batch_size,
        "peak_vram_mb": scorer_meta.get("peak_vram_mb"),
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_pair": round(ms_per_pair, 3),
        "pairs_input_sha256": pairs_sha256,
        "scores_jsonl_sha256": scores_sha256,
        "a774_pair_count": len(a774_pairs),
        "source_sentence_count": len(sources),
        "hard_negative_count": len(hard_negatives),
        "total_pair_count": len(all_pairs),
        "counts_by_condition": counts_by_condition,
        "counts_by_hard_negative_subtype": counts_by_hn_subtype,
        "veto_taus": [float(t) for t in veto_taus],
        "thresholds": [float(t) for t in thresholds],
        "i6_default_off_check": i6_check,
        "arms": arm_reports,
    }
    summary_sha256 = write_json_atomic(out_path / "summary.json", summary)
    summary["summary_sha256"] = summary_sha256
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Contradiction-aware bidirectional NLI calibration pilot (R313/A801)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run",
        help="Run batched RTX 3090 DeBERTa-NLI calibration pilot across all 3 arms.",
    )
    p_run.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS_PATH)
    p_run.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--model-id", type=str, default=DEBERTA_NLI_MODEL_ID)
    p_run.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        res = run_calibration_pilot(
            pairs_path=args.pairs,
            out_dir=args.out,
            model_id=args.model_id,
            batch_size=args.batch_size,
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
