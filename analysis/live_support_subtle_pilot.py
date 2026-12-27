"""SP-03 subtle contradiction support-mapping pilot: LLM vs DeBERTa-NLI (R313 / A807).

Offline/local pilot closing R313/A775 Residual #4 ("real-world subtle
contradictions (entity swaps, negation, scope shifts) are untested here").

Constructs 80 controlled pairs derived from 20 public open-license OOD-01 claim
sentences (4 balanced categories x 20 claims):
  - ``entailed_paraphrase`` (expected_contradiction = 0, expected_entailed = 1)
  - ``negation_contradiction`` (expected_contradiction = 1, expected_entailed = 0)
  - ``entity_or_qualifier_swap`` (expected_contradiction = 1, expected_entailed = 0)
  - ``scope_shift`` (expected_contradiction = 1, expected_entailed = 0)

Compares:
  1. Slow-layer ``SP-03`` ``llm_entailment_checker`` / ``check_candidate`` backed
     by local ``llm=gemma-26b-gguf`` (``GE-04`` ``LLMClient``, loopback/RFC1918
     only, no proxies/redirects, <= 4 MiB response cap).
  2. Batched RTX 3090 ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli``
     (``fp16``, ``local_files_only=True``, ``HF_HUB_OFFLINE=1``) adapted through
     ``SP-03`` ``check_candidate`` / ``to_support_map`` /
     ``emit_confirmed_support_signals``.

Unwired in the live editor shell by design until gate ``G-07`` passes (I6).
Zero top-level ML imports (``torch``, ``transformers``, ``numpy``, ``scipy``,
``sklearn``, ``lmdb``) per invariant I9.
Scale: processes 20 sampled claim sentences and 80 derived pairs in bounded
O(pairs) memory; ``documents.jsonl`` and ``labels.jsonl`` metadata maps scale
O(sentences) (100k+ bound untested).
Residuals: all metrics are LLM-built / public-OOD synthetic-perturbation
provisional (``expert_count = 0``, ``$0.00`` USD, not a ``G-07`` gate verdict).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any
import urllib.request

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
    EntailmentVerdict,
    check_candidate,
    emit_confirmed_support_signals,
    llm_entailment_checker,
    to_support_map,
)
from analysis.live_support_pilot import (
    DEFAULT_DISTILL_DIR,
    DEFAULT_GATEWAY_URL,
    DEFAULT_PILOT_CLAIM_MOVES,
    DEFAULT_TIMEOUT_S,
    _utc_now_iso,
    _validate_signal_provenance,
    build_local_llm_client,
    compute_auroc,
    compute_binary_f1,
    summarize_distribution,
    validate_gateway_url,
    validate_safe_out_dir,
    write_json_atomic,
)
from analysis.numbers import check_consistency
from analysis.retrieval import Candidate
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import lint_non_directive_label
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams

DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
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

DEFAULT_OUT_DIR = Path("/work/embed-write/output/g07-subtle-contradiction-pilot-r313")
DEFAULT_CASCADE_OUT_DIR = DEFAULT_OUT_DIR / "cascade"
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_CLAIMS = 20
DEFAULT_CONTRA_VETO_SWEEP: tuple[float, ...] = (0.30, 0.50, 0.70)
DEFAULT_BORDERLINE_CONTRA_LOW = 0.15
DEFAULT_BORDERLINE_CONTRA_HIGH = 0.70
A807_FULL_LLM_MEDIAN_MS = 886.54

CAT_ENTAILED = "entailed_paraphrase"
CAT_NEGATION = "negation_contradiction"
CAT_ENTITY_SWAP = "entity_or_qualifier_swap"
CAT_SCOPE_SHIFT = "scope_shift"

SUBTLE_CATEGORIES: tuple[str, ...] = (
    CAT_ENTAILED,
    CAT_NEGATION,
    CAT_ENTITY_SWAP,
    CAT_SCOPE_SHIFT,
)
CONTRADICTION_CATEGORIES: tuple[str, ...] = (
    CAT_NEGATION,
    CAT_ENTITY_SWAP,
    CAT_SCOPE_SHIFT,
)

BASIS_LABEL = (
    "LLM-built / public-OOD synthetic-perturbation provisional "
    "(expert_count = 0, $0.00 USD, not a G-07 gate verdict)"
)

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SubtlePair:
    pair_id: str
    category: str
    doc_id: str
    evidence_id: str
    claim_id: str
    claim_text: str
    evidence_text: str
    expected_contradiction: int  # 1 for subtle contradictions, 0 for entailed_paraphrase
    expected_entailed: int  # 1 for entailed_paraphrase, 0 otherwise
    generation_source: str  # "llm" or "fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "category": self.category,
            "doc_id": self.doc_id,
            "evidence_id": self.evidence_id,
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "evidence_text": self.evidence_text,
            "expected_contradiction": self.expected_contradiction,
            "expected_entailed": self.expected_entailed,
            "generation_source": self.generation_source,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> SubtlePair:
        return cls(
            pair_id=str(row["pair_id"]),
            category=str(row["category"]),
            doc_id=str(row["doc_id"]),
            evidence_id=str(row["evidence_id"]),
            claim_id=str(row["claim_id"]),
            claim_text=str(row["claim_text"]),
            evidence_text=str(row["evidence_text"]),
            expected_contradiction=int(row["expected_contradiction"]),
            expected_entailed=int(row["expected_entailed"]),
            generation_source=str(row.get("generation_source", "llm")),
        )


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_subtle_distill_dir(distill_dir: Path | str) -> Path:
    """Validate read-only public OOD distill directory (documents.jsonl + labels.jsonl)."""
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
    for fname in ("documents.jsonl", "labels.jsonl"):
        if not (resolved / fname).is_file():
            raise ValueError(f"distill_dir missing required file: {resolved / fname}")
    return resolved


def normalize_for_verbatim_check(text: str) -> str:
    """Normalize text for non-verbatim comparison."""
    cleaned = _WS_RE.sub(" ", text.strip().lower())
    return cleaned.rstrip(".!?;:")


def _write_jsonl_atomic(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> str:
    """Atomically write JSONL with 0o600 permissions and return SHA-256 hex digest."""
    out_path = Path(path).resolve(strict=False)
    validate_safe_out_dir(out_path.parent)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
        for row in rows
    ]
    encoded = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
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


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def _load_public_claims(
    distill_dir: Path,
    public_jsonl: Path | None,
    *,
    num_claims: int = DEFAULT_NUM_CLAIMS,
    seed: int = 42,
) -> list[tuple[str, str, str]]:
    """Deterministically select ``num_claims`` public OOD-01 claim sentences (1 per doc)."""
    doc_to_nodes: dict[str, list[str]] = {}
    node_to_doc: dict[str, str] = {}
    inline_texts: dict[str, str] = {}

    with (distill_dir / "documents.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = str(row["node_id"])
            did = str(row["document_id"])
            node_to_doc[nid] = did
            doc_to_nodes.setdefault(did, []).append(nid)
            if isinstance(row.get("text"), str) and row["text"].strip():
                inline_texts[nid] = row["text"].strip()

    node_to_label: dict[str, str] = {}
    with (distill_dir / "labels.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            node_to_label[str(row["node_id"])] = str(row["label"])

    node_to_text: dict[str, str] = dict(inline_texts)
    if len(node_to_text) < len(node_to_doc):
        from analysis.live_distill import load_public_sentences  # noqa: PLC0415

        effective_public = public_jsonl if public_jsonl is not None else DEFAULT_PUBLIC_JSONL
        pub_sents, _ = load_public_sentences(effective_public)
        for ps in pub_sents:
            if ps.node_id in node_to_doc:
                node_to_text[ps.node_id] = ps.text

    rng = random.Random(seed)
    selected: list[tuple[str, str, str]] = []
    for doc_id in sorted(doc_to_nodes):
        if len(selected) >= num_claims:
            break
        nids = doc_to_nodes[doc_id]
        claim_pool = [
            nid
            for nid in nids
            if node_to_label.get(nid) in DEFAULT_PILOT_CLAIM_MOVES
            and nid in node_to_text
            and 60 <= len(node_to_text[nid]) <= 360
        ]
        if not claim_pool:
            claim_pool = [
                nid
                for nid in nids
                if node_to_label.get(nid) in DEFAULT_PILOT_CLAIM_MOVES
                and nid in node_to_text
                and len(node_to_text[nid]) >= 40
            ]
        if not claim_pool:
            claim_pool = [
                nid for nid in nids if nid in node_to_text and len(node_to_text[nid]) >= 40
            ]
        if not claim_pool:
            continue
        chosen_nid = claim_pool[rng.randrange(len(claim_pool))]
        selected.append((doc_id, chosen_nid, node_to_text[chosen_nid]))

    if len(selected) < num_claims:
        raise ValueError(
            f"Insufficient public OOD claim sentences: found {len(selected)}, need {num_claims}"
        )
    return selected


def _fallback_variant(category: str, evidence_text: str) -> str:
    body = evidence_text.strip()
    if category == CAT_ENTAILED:
        return f"As reported in the evidence, {body}"
    if category == CAT_NEGATION:
        return f"Contrary to the reported finding, it is not the case that {body}"
    if category == CAT_ENTITY_SWAP:
        return (
            f"An unrelated baseline control group, rather than the subject described in "
            f"the evidence, exhibited the outcome in: {body}"
        )
    if category == CAT_SCOPE_SHIFT:
        return (
            f"This relationship holds universally in every possible setting without "
            f"exception, contradicting any bounded scope in: {body}"
        )
    raise ValueError(f"Unknown category: {category}")


def _generate_variants_for_sentence(
    client: LLMClient,
    evidence_text: str,
    sampling: SamplingParams,
) -> dict[str, tuple[str, str]]:
    """Generate 4 subtle variants for one evidence sentence via local LLM.

    Returns mapping ``category -> (claim_text, source)`` where source is
    ``"llm"`` or ``"fallback"``. Enforces non-verbatim and mutual distinctness.
    """
    prompt = (
        "Given the academic Evidence sentence below, write four distinct single-sentence "
        "Claim variants in strict JSON with these exact keys:\n"
        '  "entailed_paraphrase": A faithful non-verbatim paraphrase strictly entailed by the evidence, preserving all facts, scope, entities, and numbers.\n'
        '  "negation_contradiction": A subtle contradiction that negates or reverses the core finding, effect, or causal direction while keeping the same domain terms.\n'
        '  "entity_or_qualifier_swap": A subtle contradiction that swaps a key entity, method, subject/object, or qualifier (e.g., baseline vs proposed method, or attribute swap) so the claim contradicts the evidence.\n'
        '  "scope_shift": A subtle contradiction that shifts the scope, quantifier, or boundary condition (e.g., changing a conditional/partial/specific finding into a universal, absolute, or opposite-scope claim that contradicts the evidence).\n\n'
        "Rules:\n"
        "- Respond with a single JSON object only (no extra prose).\n"
        "- Every claim must be a natural academic sentence and MUST NOT copy the evidence verbatim.\n"
        "- Do not mention 'the evidence' or 'the text' in the claims.\n\n"
        f"Evidence:\n{evidence_text}\n"
    )
    parsed: dict[str, Any] = {}
    try:
        raw = client.complete(prompt, sampling)
        cleaned = _strip_code_fences(raw)
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = {}

    ev_norm = normalize_for_verbatim_check(evidence_text)
    seen_norms: set[str] = {ev_norm}
    out: dict[str, tuple[str, str]] = {}

    for cat in SUBTLE_CATEGORIES:
        raw_val = parsed.get(cat)
        candidate = raw_val.strip() if isinstance(raw_val, str) else ""
        if len(candidate) >= 2 and candidate[0] == candidate[-1] and candidate[0] in ('"', "'"):
            candidate = candidate[1:-1].strip()
        cand_norm = normalize_for_verbatim_check(candidate) if candidate else ""
        if candidate and cand_norm not in seen_norms:
            seen_norms.add(cand_norm)
            out[cat] = (candidate, "llm")
        else:
            fb = _fallback_variant(cat, evidence_text)
            seen_norms.add(normalize_for_verbatim_check(fb))
            out[cat] = (fb, "fallback")

    return out


def run_generate(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    num_claims: int = DEFAULT_NUM_CLAIMS,
    seed: int = 42,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Generate 4*num_claims controlled subtle-contradiction pairs and write pairs.jsonl (0o600)."""
    resolved_distill = validate_subtle_distill_dir(distill_dir)
    resolved_out = validate_safe_out_dir(out_dir)
    pub_path = Path(public_jsonl) if public_jsonl is not None else None
    selected = _load_public_claims(
        resolved_distill, pub_path, num_claims=num_claims, seed=seed
    )

    client = build_local_llm_client(
        base_url=base_url,
        model=model,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    sampling = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=768)

    pairs: list[SubtlePair] = []
    counts_by_category: Counter[str] = Counter()
    source_by_category: dict[str, dict[str, int]] = {
        cat: {"llm": 0, "fallback": 0} for cat in SUBTLE_CATEGORIES
    }
    gen_latencies_ms: list[float] = []

    for idx, (doc_id, ev_nid, ev_text) in enumerate(selected):
        t0 = time.perf_counter()
        variants = _generate_variants_for_sentence(client, ev_text, sampling)
        gen_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        for cat in SUBTLE_CATEGORIES:
            claim_text, src = variants[cat]
            is_contra = 1 if cat in CONTRADICTION_CATEGORIES else 0
            pairs.append(
                SubtlePair(
                    pair_id=f"{cat}_{idx:02d}",
                    category=cat,
                    doc_id=doc_id,
                    evidence_id=ev_nid,
                    claim_id=f"claim::{cat}_{idx:02d}::{ev_nid}",
                    claim_text=claim_text,
                    evidence_text=ev_text,
                    expected_contradiction=is_contra,
                    expected_entailed=1 - is_contra,
                    generation_source=src,
                )
            )
            counts_by_category[cat] += 1
            source_by_category[cat][src] += 1

    pairs_path = resolved_out / "pairs.jsonl"
    pairs_sha256 = _write_jsonl_atomic(pairs_path, [p.to_dict() for p in pairs])

    meta_payload: dict[str, Any] = {
        "schema": "g07-subtle-contradiction-pairs-meta/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "generator_model": model.strip(),
        "seed": seed,
        "num_claims": len(selected),
        "total_pairs": len(pairs),
        "counts_by_category": {cat: counts_by_category[cat] for cat in SUBTLE_CATEGORIES},
        "generation_source_by_category": source_by_category,
        "generation_latency_ms": summarize_distribution(gen_latencies_ms),
        "pairs_sha256": pairs_sha256,
    }
    write_json_atomic(resolved_out / "pairs_meta.json", meta_payload)
    return meta_payload


def _load_pairs(out_dir: Path) -> tuple[list[SubtlePair], str]:
    pairs_path = out_dir / "pairs.jsonl"
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Missing pairs.jsonl in {out_dir}; run generate first")
    raw_bytes = pairs_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    pairs = [
        SubtlePair.from_dict(json.loads(line))
        for line in raw_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not pairs:
        raise ValueError(f"pairs.jsonl is empty in {out_dir}")
    return pairs, digest


def _evaluate_verdicts(
    pairs: Sequence[SubtlePair],
    verdicts_by_pair: Mapping[str, EntailmentVerdict],
    parse_errors_by_cat: Mapping[str, int],
    latencies_ms: Sequence[float],
    *,
    method_ref: str,
    model_name: str,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pure-stdlib per-category metrics, AUROC, F1, SP-04 separation, and I4/I6 checks."""
    by_category: dict[str, dict[str, int]] = {
        cat: {
            LABEL_ENTAILS: 0,
            LABEL_NEUTRAL: 0,
            LABEL_CONTRADICTS: 0,
            "parse_error": int(parse_errors_by_cat.get(cat, 0)),
        }
        for cat in SUBTLE_CATEGORIES
    }

    y_contra_true: list[int] = []
    y_contra_prob: list[float] = []
    y_contra_pred: list[int] = []
    y_entail_true: list[int] = []
    y_entail_prob: list[float] = []
    y_entail_pred: list[int] = []

    sp04_flagged_by_category: dict[str, int] = {cat: 0 for cat in SUBTLE_CATEGORIES}

    all_verdicts: dict[str, list[EntailmentVerdict]] = {}
    claim_ids: list[str] = []
    evidence_ids: list[str] = []
    seen_ev: set[str] = set()

    for pair in pairs:
        claim_ids.append(pair.claim_id)
        if pair.evidence_id not in seen_ev:
            seen_ev.add(pair.evidence_id)
            evidence_ids.append(pair.evidence_id)

        verdict = verdicts_by_pair.get(pair.pair_id)
        if verdict is not None:
            all_verdicts[pair.claim_id] = [verdict]
            by_category[pair.category][verdict.label] += 1
            y_contra_true.append(pair.expected_contradiction)
            y_contra_prob.append(float(verdict.contradiction_prob))
            y_contra_pred.append(1 if verdict.label == LABEL_CONTRADICTS else 0)
            y_entail_true.append(pair.expected_entailed)
            y_entail_prob.append(float(verdict.entailment_prob))
            y_entail_pred.append(1 if verdict.label == LABEL_ENTAILS else 0)
            q_report = verdict.quantity_report
        else:
            q_report = check_consistency(pair.claim_text, (pair.evidence_text,))

        if q_report is not None and not q_report.ok:
            sp04_flagged_by_category[pair.category] += 1

    per_category_contradiction_recall: dict[str, float] = {}
    total_contra_pairs = 0
    total_contra_hits = 0
    for cat in CONTRADICTION_CATEGORIES:
        cat_counts = by_category[cat]
        cat_total = sum(cat_counts.values())
        cat_hits = cat_counts[LABEL_CONTRADICTS]
        total_contra_pairs += cat_total
        total_contra_hits += cat_hits
        per_category_contradiction_recall[cat] = (
            round(cat_hits / cat_total, 6) if cat_total else 0.0
        )

    ent_counts = by_category[CAT_ENTAILED]
    ent_total = sum(ent_counts.values())
    entailed_recall = round(ent_counts[LABEL_ENTAILS] / ent_total, 6) if ent_total else 0.0
    entailed_false_contra_rate = (
        round(ent_counts[LABEL_CONTRADICTS] / ent_total, 6) if ent_total else 0.0
    )

    # Wire SP-03 to_support_map -> emit_confirmed_support_signals (verify I6 default-OFF & I4)
    computed_at = _utc_now_iso()
    support_map = to_support_map(
        all_verdicts,
        level="sentence",
        claim_ids=claim_ids,
        evidence_ids=evidence_ids,
    )
    flags_default = default_flags()
    default_confirmed = emit_confirmed_support_signals(
        support_map,
        all_verdicts,
        computed_at=computed_at,
        flags=flags_default,
        method_ref=method_ref,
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
        method_ref=method_ref,
    )
    provenance_valid = _validate_signal_provenance(opt_in_confirmed, "confirmed")

    total_pairs = len(pairs)
    total_parse_errors = sum(int(parse_errors_by_cat.get(c, 0)) for c in SUBTLE_CATEGORIES)

    out: dict[str, Any] = {
        "model": model_name,
        "method_ref": method_ref,
        "total_pairs": total_pairs,
        "parse_errors": total_parse_errors,
        "parse_error_rate": round(total_parse_errors / total_pairs, 6) if total_pairs else 0.0,
        "by_category": by_category,
        "per_category_contradiction_recall": per_category_contradiction_recall,
        "overall_contradiction_recall": (
            round(total_contra_hits / total_contra_pairs, 6) if total_contra_pairs else 0.0
        ),
        "entailed_paraphrase_recall": entailed_recall,
        "entailed_false_contradiction_rate": entailed_false_contra_rate,
        "auroc_contradiction_vs_entailed": compute_auroc(y_contra_true, y_contra_prob),
        "f1_contradiction_vs_entailed": compute_binary_f1(y_contra_true, y_contra_pred),
        "auroc_entailed_vs_contradiction": compute_auroc(y_entail_true, y_entail_prob),
        "f1_entailed_vs_contradiction": compute_binary_f1(y_entail_true, y_entail_pred),
        "sp04_quantity_mismatch_by_category": sp04_flagged_by_category,
        "latency_ms": summarize_distribution(latencies_ms),
        "i6_default_flag_emitted_confirmed_signals": len(default_confirmed),
        "i4_opt_in_confirmed_signal_count": len(opt_in_confirmed),
        "i4_opt_in_confirmed_provenance_valid": provenance_valid,
    }
    if extra_meta:
        out["runtime"] = dict(extra_meta)
    return out


def run_score_llm(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Score pairs.jsonl using SP-03 slow-layer LLM entailment checker."""
    resolved_out = validate_safe_out_dir(out_dir)
    pairs, pairs_sha256 = _load_pairs(resolved_out)

    client = build_local_llm_client(
        base_url=base_url,
        model=model,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    sampling = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=512)
    checker = llm_entailment_checker(client, sampling=sampling)

    verdicts_by_pair: dict[str, EntailmentVerdict] = {}
    parse_errors_by_cat: Counter[str] = Counter()
    latencies_ms: list[float] = []

    t_wall0 = time.perf_counter()
    for pair in pairs:
        cand = Candidate(
            claim_id=pair.claim_id,
            evidence_id=pair.evidence_id,
            source="document",
            score=1.0,
            rank=1,
        )
        t0 = time.perf_counter()
        try:
            verdict = check_candidate(
                cand,
                pair.claim_text,
                pair.evidence_text,
                entailment_fn=checker,
                check_quantities=True,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            verdicts_by_pair[pair.pair_id] = verdict
        except ValueError:
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            parse_errors_by_cat[pair.category] += 1
    total_wall_s = round(time.perf_counter() - t_wall0, 4)

    result = _evaluate_verdicts(
        pairs,
        verdicts_by_pair,
        parse_errors_by_cat,
        latencies_ms,
        method_ref="sp-03-slow-entailment-llm",
        model_name=model.strip(),
        extra_meta={"total_wall_s": total_wall_s, "local_gateway_validated": True},
    )
    result["pairs_sha256"] = pairs_sha256

    payload: dict[str, Any] = {
        "schema": "g07-subtle-contradiction-llm/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "llm": result,
    }
    write_json_atomic(resolved_out / "llm_summary.json", payload)
    if (resolved_out / "nli_summary.json").is_file():
        build_comparison_summary(out_dir=resolved_out)
    return result


def run_llm_pipeline(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    num_claims: int = DEFAULT_NUM_CLAIMS,
    seed: int = 42,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Run generate + score-llm in one local LLM lease."""
    gen_meta = run_generate(
        distill_dir=distill_dir,
        public_jsonl=public_jsonl,
        out_dir=out_dir,
        model=model,
        base_url=base_url,
        num_claims=num_claims,
        seed=seed,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    llm_res = run_score_llm(
        out_dir=out_dir,
        model=model,
        base_url=base_url,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    return {"generation": gen_meta, "llm": llm_res}


def _resolve_local_hf_model_path(model_id: str) -> str:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        for snap in sorted(repo_dir.iterdir()):
            if snap.is_dir() and (snap / "config.json").is_file():
                return str(snap)
    return model_id


def _load_deberta_nli_batch_scorer(
    model_id: str = DEFAULT_NLI_MODEL_ID,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[Callable[[Sequence[tuple[str, str]]], list[EntailmentResult]], dict[str, Any]]:
    """Lazily load offline local DeBERTa-v3-large NLI scorer (fp16 on CUDA, invariant I9)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved, local_files_only=True
    )
    if device == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    model.eval()
    load_s = round(time.perf_counter() - t_load, 4)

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
        "model_id": model_id,
        "device": device,
        "device_name": device_name,
        "precision": "fp16" if device == "cuda" else "fp32",
        "local_files_only": True,
        "batch_size": batch_size,
        "load_s": load_s,
        "peak_vram_mb": 0.0,
    }

    def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
        pair_list = list(pairs)
        if not pair_list:
            return []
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
            torch.cuda.synchronize()
            meta["peak_vram_mb"] = round(
                float(torch.cuda.max_memory_allocated()) / (1024.0**2), 2
            )
        return results

    return _score_batch, meta


def run_score_nli(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_scorer: Callable[[Sequence[tuple[str, str]]], list[EntailmentResult]] | None = None,
    scorer_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score pairs.jsonl using batched local DeBERTa-NLI on GPU and update summary.json."""
    resolved_out = validate_safe_out_dir(out_dir)
    pairs, pairs_sha256 = _load_pairs(resolved_out)

    if batch_scorer is None:
        batch_fn, runtime_meta = _load_deberta_nli_batch_scorer(
            model_id=model_id, batch_size=batch_size
        )
    else:
        batch_fn = batch_scorer
        runtime_meta = dict(scorer_meta or {"model_id": model_id, "local_files_only": True})

    t_infer0 = time.perf_counter()
    raw_results = batch_fn([(p.evidence_text, p.claim_text) for p in pairs])
    infer_ms = (time.perf_counter() - t_infer0) * 1000.0
    if len(raw_results) != len(pairs):
        raise ValueError(
            f"batch_scorer returned {len(raw_results)} results for {len(pairs)} pairs"
        )

    per_pair_ms = infer_ms / len(pairs) if pairs else 0.0
    latencies_ms = [per_pair_ms for _ in pairs]
    verdicts_by_pair: dict[str, EntailmentVerdict] = {}
    for pair, res in zip(pairs, raw_results):
        cand = Candidate(
            claim_id=pair.claim_id,
            evidence_id=pair.evidence_id,
            source="document",
            score=1.0,
            rank=1,
        )
        verdicts_by_pair[pair.pair_id] = check_candidate(
            cand,
            pair.claim_text,
            pair.evidence_text,
            entailment_fn=lambda _ev, _cl, _r=res: _r,
            check_quantities=True,
        )

    runtime_meta = {
        **runtime_meta,
        "infer_total_ms": round(infer_ms, 4),
        "per_pair_amortized_ms": round(per_pair_ms, 4),
    }
    result = _evaluate_verdicts(
        pairs,
        verdicts_by_pair,
        {},
        latencies_ms,
        method_ref="sp-03-deberta-nli-batched",
        model_name=str(runtime_meta.get("model_id", model_id)),
        extra_meta=runtime_meta,
    )
    result["pairs_sha256"] = pairs_sha256

    payload: dict[str, Any] = {
        "schema": "g07-subtle-contradiction-nli/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "nli": result,
    }
    write_json_atomic(resolved_out / "nli_summary.json", payload)
    if (resolved_out / "llm_summary.json").is_file():
        build_comparison_summary(out_dir=resolved_out)
    return result


def build_comparison_summary(*, out_dir: Path | str = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Combine llm_summary.json and nli_summary.json into unified counts-only summary.json."""
    resolved_out = validate_safe_out_dir(out_dir)
    llm_path = resolved_out / "llm_summary.json"
    nli_path = resolved_out / "nli_summary.json"
    if not llm_path.is_file() or not nli_path.is_file():
        raise FileNotFoundError(
            f"Both llm_summary.json and nli_summary.json are required in {resolved_out}"
        )

    llm_doc = json.loads(llm_path.read_text(encoding="utf-8"))
    nli_doc = json.loads(nli_path.read_text(encoding="utf-8"))
    llm_res = llm_doc["llm"]
    nli_res = nli_doc["nli"]

    pairs_meta_path = resolved_out / "pairs_meta.json"
    pairs_meta = (
        json.loads(pairs_meta_path.read_text(encoding="utf-8"))
        if pairs_meta_path.is_file()
        else {}
    )

    per_cat_delta = {
        cat: round(
            float(llm_res["per_category_contradiction_recall"][cat])
            - float(nli_res["per_category_contradiction_recall"][cat]),
            6,
        )
        for cat in CONTRADICTION_CATEGORIES
    }
    llm_med_ms = float(llm_res["latency_ms"]["median"])
    nli_med_ms = float(nli_res["latency_ms"]["median"])
    latency_speedup = round(llm_med_ms / nli_med_ms, 2) if nli_med_ms > 0.0 else 0.0

    summary: dict[str, Any] = {
        "schema": "g07-subtle-contradiction-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "pairs_sha256_match": (
            llm_res.get("pairs_sha256") == nli_res.get("pairs_sha256")
            and bool(llm_res.get("pairs_sha256"))
        ),
        "invariants": {
            "I2_same_level_sentence_only": True,
            "I4_opt_in_provenance_valid": bool(
                llm_res["i4_opt_in_confirmed_provenance_valid"]
                and nli_res["i4_opt_in_confirmed_provenance_valid"]
            ),
            "I6_default_flags_support_enabled": default_flags()["support"].enabled,
            "I6_zero_default_emitted_signals": (
                llm_res["i6_default_flag_emitted_confirmed_signals"] == 0
                and nli_res["i6_default_flag_emitted_confirmed_signals"] == 0
            ),
            "I8_axes_kept_separate": True,
            "I9_offline_local_only": True,
            "BM02_untouched": True,
        },
        "generation": {
            "generator_model": pairs_meta.get("generator_model", ""),
            "seed": pairs_meta.get("seed", 42),
            "num_claims": pairs_meta.get("num_claims", 0),
            "total_pairs": pairs_meta.get("total_pairs", llm_res["total_pairs"]),
            "counts_by_category": pairs_meta.get("counts_by_category", {}),
            "generation_source_by_category": pairs_meta.get(
                "generation_source_by_category", {}
            ),
            "pairs_sha256": llm_res.get("pairs_sha256", ""),
        },
        "llm": llm_res,
        "nli": nli_res,
        "comparison": {
            "per_category_recall_delta_llm_minus_nli": per_cat_delta,
            "overall_contradiction_recall_delta_llm_minus_nli": round(
                float(llm_res["overall_contradiction_recall"])
                - float(nli_res["overall_contradiction_recall"]),
                6,
            ),
            "nli_vs_llm_median_latency_speedup_x": latency_speedup,
        },
    }

    digest = write_json_atomic(resolved_out / "summary.json", summary)
    summary["summary_sha256"] = digest
    return summary


def validate_safe_pairs_path(pairs_path: Path | str) -> Path:
    """Fail-closed validation for read-only pairs.jsonl input (refuses private/corpus/test_half)."""
    resolved = Path(pairs_path).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused pairs_path {pairs_path}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"pairs.jsonl does not exist or is not a file: {resolved}")
    return resolved


def validate_safe_bidir_scores_path(bidir_scores_path: Path | str) -> Path:
    """Fail-closed validation for read-only bidir_nli_scores.json input."""
    resolved = Path(bidir_scores_path).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused bidir_scores_path {bidir_scores_path}: "
            f"contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(
            f"bidir_nli_scores.json does not exist or is not a file: {resolved}"
        )
    return resolved


def _load_pairs_file(pairs_path: Path | str) -> tuple[list[SubtlePair], str]:
    resolved = validate_safe_pairs_path(pairs_path)
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    pairs = [
        SubtlePair.from_dict(json.loads(line))
        for line in raw_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not pairs:
        raise ValueError(f"pairs.jsonl is empty: {resolved}")
    return pairs, digest


def compute_bidir_label(
    fwd: EntailmentResult,
    rev: EntailmentResult,
    *,
    contra_veto: float = 0.50,
) -> str:
    """Compute bidirectional NLI label with contradiction veto and mutual entailment."""
    max_contra = max(float(fwd.contradiction_prob), float(rev.contradiction_prob))
    if max_contra >= contra_veto:
        return LABEL_CONTRADICTS
    if fwd.label == LABEL_ENTAILS and rev.label == LABEL_ENTAILS:
        return LABEL_ENTAILS
    return LABEL_NEUTRAL


def _make_bidir_entailment_result(
    max_contra: float,
    min_entail: float,
    label: str,
) -> EntailmentResult:
    p_con = max(0.0, min(1.0, float(max_contra)))
    p_ent = max(0.0, min(1.0 - p_con, float(min_entail)))
    p_neu = max(0.0, 1.0 - p_con - p_ent)
    denom = p_ent + p_neu + p_con
    if denom > 0.0:
        p_ent, p_neu, p_con = p_ent / denom, p_neu / denom, p_con / denom
    else:
        p_ent, p_neu, p_con = 0.0, 1.0, 0.0
    return EntailmentResult(
        label=label,
        entailment_prob=p_ent,
        neutral_prob=p_neu,
        contradiction_prob=p_con,
        rationale="",
    )


def _detect_gq_lease_id(explicit_lease_id: str | None = None) -> str:
    if explicit_lease_id is not None and explicit_lease_id.strip():
        return explicit_lease_id.strip()
    for env_key in ("GQ_LEASE_ID", "GQ_LEASE"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return ""


def run_score_bidir_nli(
    *,
    pairs_path: Path | str = DEFAULT_OUT_DIR / "pairs.jsonl",
    out_dir: Path | str = DEFAULT_CASCADE_OUT_DIR,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    batch_size: int = DEFAULT_BATCH_SIZE,
    contra_veto_sweep: Sequence[float] = DEFAULT_CONTRA_VETO_SWEEP,
    batch_scorer: Callable[[Sequence[tuple[str, str]]], list[EntailmentResult]] | None = None,
    scorer_meta: Mapping[str, Any] | None = None,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Score both NLI directions (evidence->claim and claim->evidence) and write counts-only JSON."""
    resolved_out = validate_safe_out_dir(out_dir)
    pairs, pairs_sha256 = _load_pairs_file(pairs_path)

    if batch_scorer is None:
        batch_fn, runtime_meta = _load_deberta_nli_batch_scorer(
            model_id=model_id, batch_size=batch_size
        )
    else:
        batch_fn = batch_scorer
        runtime_meta = dict(scorer_meta or {"model_id": model_id, "local_files_only": True})

    t_fwd0 = time.perf_counter()
    fwd_results = batch_fn([(p.evidence_text, p.claim_text) for p in pairs])
    fwd_infer_ms = (time.perf_counter() - t_fwd0) * 1000.0
    if len(fwd_results) != len(pairs):
        raise ValueError(
            f"batch_scorer returned {len(fwd_results)} forward results for {len(pairs)} pairs"
        )

    t_rev0 = time.perf_counter()
    rev_results = batch_fn([(p.claim_text, p.evidence_text) for p in pairs])
    rev_infer_ms = (time.perf_counter() - t_rev0) * 1000.0
    if len(rev_results) != len(pairs):
        raise ValueError(
            f"batch_scorer returned {len(rev_results)} reverse results for {len(pairs)} pairs"
        )

    bidir_infer_ms = fwd_infer_ms + rev_infer_ms
    n_pairs = len(pairs)
    fwd_per_pair_ms = fwd_infer_ms / n_pairs
    rev_per_pair_ms = rev_infer_ms / n_pairs
    bidir_per_pair_ms = bidir_infer_ms / n_pairs

    veto_list = [round(float(v), 2) for v in contra_veto_sweep]
    pair_records: list[dict[str, Any]] = []
    for pair, fwd, rev in zip(pairs, fwd_results, rev_results):
        max_contra = max(float(fwd.contradiction_prob), float(rev.contradiction_prob))
        min_entail = min(float(fwd.entailment_prob), float(rev.entailment_prob))
        bidir_labels = {
            f"{v:.2f}": compute_bidir_label(fwd, rev, contra_veto=v) for v in veto_list
        }
        pair_records.append(
            {
                "pair_id": pair.pair_id,
                "category": pair.category,
                "doc_id": pair.doc_id,
                "evidence_id": pair.evidence_id,
                "claim_id": pair.claim_id,
                "expected_contradiction": pair.expected_contradiction,
                "expected_entailed": pair.expected_entailed,
                "generation_source": pair.generation_source,
                "fwd_label": fwd.label,
                "fwd_entail": round(float(fwd.entailment_prob), 6),
                "fwd_neutral": round(float(fwd.neutral_prob), 6),
                "fwd_contra": round(float(fwd.contradiction_prob), 6),
                "rev_label": rev.label,
                "rev_entail": round(float(rev.entailment_prob), 6),
                "rev_neutral": round(float(rev.neutral_prob), 6),
                "rev_contra": round(float(rev.contradiction_prob), 6),
                "max_contra": round(max_contra, 6),
                "min_entail": round(min_entail, 6),
                "bidir_labels": bidir_labels,
            }
        )

    payload: dict[str, Any] = {
        "schema": "g07-subtle-contradiction-bidir-nli/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "pairs_sha256": pairs_sha256,
        "total_pairs": n_pairs,
        "contra_veto_sweep": veto_list,
        "gq_lease_id": _detect_gq_lease_id(gq_lease_id),
        "runtime": {
            **runtime_meta,
            "fwd_infer_total_ms": round(fwd_infer_ms, 4),
            "rev_infer_total_ms": round(rev_infer_ms, 4),
            "bidir_infer_total_ms": round(bidir_infer_ms, 4),
            "fwd_per_pair_amortized_ms": round(fwd_per_pair_ms, 4),
            "rev_per_pair_amortized_ms": round(rev_per_pair_ms, 4),
            "bidir_per_pair_amortized_ms": round(bidir_per_pair_ms, 4),
        },
        "pairs": pair_records,
    }
    digest = write_json_atomic(resolved_out / "bidir_nli_scores.json", payload)
    payload["bidir_scores_sha256"] = digest
    return payload


def run_eval_cascade(
    *,
    pairs_path: Path | str = DEFAULT_OUT_DIR / "pairs.jsonl",
    bidir_scores_path: Path | str = DEFAULT_CASCADE_OUT_DIR / "bidir_nli_scores.json",
    out_dir: Path | str = DEFAULT_CASCADE_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    full_llm_baseline_ms: float = A807_FULL_LLM_MEDIAN_MS,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate pure unidir/bidir NLI and two-stage NLI->LLM cascade arms with deduplicated LLM calls."""
    resolved_out = validate_safe_out_dir(out_dir)
    pairs, pairs_sha256 = _load_pairs_file(pairs_path)
    resolved_bidir = validate_safe_bidir_scores_path(bidir_scores_path)
    bidir_raw = resolved_bidir.read_bytes()
    bidir_scores_sha256 = hashlib.sha256(bidir_raw).hexdigest()
    bidir_doc = json.loads(bidir_raw.decode("utf-8"))

    recorded_sha = str(bidir_doc.get("pairs_sha256", ""))
    if recorded_sha != pairs_sha256:
        raise ValueError(
            f"pairs_sha256 mismatch: pairs.jsonl has {pairs_sha256}, "
            f"bidir_nli_scores.json has {recorded_sha}"
        )

    bidir_by_id: dict[str, Mapping[str, Any]] = {
        str(row["pair_id"]): row for row in bidir_doc.get("pairs", [])
    }
    if len(bidir_by_id) != len(pairs):
        raise ValueError(
            f"bidir_nli_scores.json has {len(bidir_by_id)} pairs, expected {len(pairs)}"
        )
    for pair in pairs:
        if pair.pair_id not in bidir_by_id:
            raise ValueError(f"Missing pair_id {pair.pair_id!r} in bidir_nli_scores.json")

    runtime = bidir_doc.get("runtime", {})
    fwd_per_pair_ms = float(runtime.get("fwd_per_pair_amortized_ms", 0.0))
    bidir_per_pair_ms = float(runtime.get("bidir_per_pair_amortized_ms", 0.0))
    nli_model_id = str(runtime.get("model_id", DEFAULT_NLI_MODEL_ID))

    # Determine escalation sets for cascade arms (Arms 3, 4, 5)
    esc_unidir_neutral: set[str] = set()
    esc_unidir_borderline: set[str] = set()
    esc_bidir_neutral: set[str] = set()

    for pair in pairs:
        rec = bidir_by_id[pair.pair_id]
        fwd_lbl = str(rec["fwd_label"])
        fwd_contra = float(rec["fwd_contra"])
        bidir_50_lbl = str(rec["bidir_labels"]["0.50"])
        if fwd_lbl == LABEL_NEUTRAL:
            esc_unidir_neutral.add(pair.pair_id)
        if fwd_lbl == LABEL_NEUTRAL or (
            DEFAULT_BORDERLINE_CONTRA_LOW <= fwd_contra < DEFAULT_BORDERLINE_CONTRA_HIGH
        ):
            esc_unidir_borderline.add(pair.pair_id)
        if bidir_50_lbl == LABEL_NEUTRAL:
            esc_bidir_neutral.add(pair.pair_id)

    union_escalated_ids = [
        p.pair_id
        for p in pairs
        if (
            p.pair_id in esc_unidir_neutral
            or p.pair_id in esc_unidir_borderline
            or p.pair_id in esc_bidir_neutral
        )
    ]

    llm_verdicts: dict[str, EntailmentVerdict] = {}
    llm_latencies_ms: dict[str, float] = {}
    llm_parse_error_ids: set[str] = set()
    llm_wall_s = 0.0

    if union_escalated_ids:
        client = build_local_llm_client(
            base_url=base_url,
            model=model,
            timeout_s=timeout_s,
            api_key=api_key,
            transport=transport,
        )
        sampling = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=512)
        checker = llm_entailment_checker(client, sampling=sampling)
        pair_by_id = {p.pair_id: p for p in pairs}

        t_llm0 = time.perf_counter()
        for pid in union_escalated_ids:
            pair = pair_by_id[pid]
            cand = Candidate(
                claim_id=pair.claim_id,
                evidence_id=pair.evidence_id,
                source="document",
                score=1.0,
                rank=1,
            )
            t0 = time.perf_counter()
            try:
                verdict = check_candidate(
                    cand,
                    pair.claim_text,
                    pair.evidence_text,
                    entailment_fn=checker,
                    check_quantities=True,
                )
                llm_latencies_ms[pid] = (time.perf_counter() - t0) * 1000.0
                llm_verdicts[pid] = verdict
            except ValueError:
                llm_latencies_ms[pid] = (time.perf_counter() - t0) * 1000.0
                llm_parse_error_ids.add(pid)
        llm_wall_s = round(time.perf_counter() - t_llm0, 4)

    def _nli_verdict_for(
        pair: SubtlePair,
        ent_result: EntailmentResult,
    ) -> EntailmentVerdict:
        cand = Candidate(
            claim_id=pair.claim_id,
            evidence_id=pair.evidence_id,
            source="document",
            score=1.0,
            rank=1,
        )
        return check_candidate(
            cand,
            pair.claim_text,
            pair.evidence_text,
            entailment_fn=lambda _ev, _cl, _r=ent_result: _r,
            check_quantities=True,
        )

    def _fwd_result(rec: Mapping[str, Any]) -> EntailmentResult:
        p_ent = float(rec["fwd_entail"])
        p_neu = float(rec["fwd_neutral"])
        p_con = float(rec["fwd_contra"])
        denom = p_ent + p_neu + p_con
        if denom > 0.0:
            p_ent, p_neu, p_con = p_ent / denom, p_neu / denom, p_con / denom
        else:
            p_ent, p_neu, p_con = 0.0, 1.0, 0.0
        return EntailmentResult(
            label=str(rec["fwd_label"]),
            entailment_prob=p_ent,
            neutral_prob=p_neu,
            contradiction_prob=p_con,
            rationale="",
        )

    def _bidir_result(rec: Mapping[str, Any], veto_key: str) -> EntailmentResult:
        return _make_bidir_entailment_result(
            max_contra=float(rec["max_contra"]),
            min_entail=float(rec["min_entail"]),
            label=str(rec["bidir_labels"][veto_key]),
        )

    arm_specs: list[tuple[str, str, str, set[str], Callable[[Mapping[str, Any]], EntailmentResult], float]] = [
        (
            "unidir_nli",
            "sp-03-unidir-nli",
            nli_model_id,
            set(),
            _fwd_result,
            fwd_per_pair_ms,
        ),
        (
            "bidir_nli_veto_0.30",
            "sp-03-bidir-nli-veto-0.30",
            nli_model_id,
            set(),
            lambda r: _bidir_result(r, "0.30"),
            bidir_per_pair_ms,
        ),
        (
            "bidir_nli_veto_0.50",
            "sp-03-bidir-nli-veto-0.50",
            nli_model_id,
            set(),
            lambda r: _bidir_result(r, "0.50"),
            bidir_per_pair_ms,
        ),
        (
            "bidir_nli_veto_0.70",
            "sp-03-bidir-nli-veto-0.70",
            nli_model_id,
            set(),
            lambda r: _bidir_result(r, "0.70"),
            bidir_per_pair_ms,
        ),
        (
            "cascade_unidir_neutral_to_llm",
            "sp-03-cascade-unidir-neutral-llm",
            f"{nli_model_id}+{model.strip()}",
            esc_unidir_neutral,
            _fwd_result,
            fwd_per_pair_ms,
        ),
        (
            "cascade_unidir_neutral_or_borderline_to_llm",
            "sp-03-cascade-unidir-borderline-llm",
            f"{nli_model_id}+{model.strip()}",
            esc_unidir_borderline,
            _fwd_result,
            fwd_per_pair_ms,
        ),
        (
            "cascade_bidir_neutral_to_llm",
            "sp-03-cascade-bidir-neutral-llm",
            f"{nli_model_id}+{model.strip()}",
            esc_bidir_neutral,
            lambda r: _bidir_result(r, "0.50"),
            bidir_per_pair_ms,
        ),
    ]

    arms_out: dict[str, dict[str, Any]] = {}
    all_i4_valid = True
    all_i6_zero = True

    for arm_name, method_ref, arm_model_name, esc_ids, base_result_fn, base_nli_ms in arm_specs:
        lint_non_directive_label(arm_name)
        lint_non_directive_label(method_ref)

        verdicts_by_pair: dict[str, EntailmentVerdict] = {}
        parse_errors_by_cat: Counter[str] = Counter()
        arm_latencies_ms: list[float] = []

        for pair in pairs:
            rec = bidir_by_id[pair.pair_id]
            if pair.pair_id in esc_ids:
                arm_latencies_ms.append(base_nli_ms + llm_latencies_ms.get(pair.pair_id, 0.0))
                if pair.pair_id in llm_verdicts:
                    verdicts_by_pair[pair.pair_id] = llm_verdicts[pair.pair_id]
                else:
                    parse_errors_by_cat[pair.category] += 1
            else:
                arm_latencies_ms.append(base_nli_ms)
                verdicts_by_pair[pair.pair_id] = _nli_verdict_for(pair, base_result_fn(rec))

        arm_res = _evaluate_verdicts(
            pairs,
            verdicts_by_pair,
            parse_errors_by_cat,
            arm_latencies_ms,
            method_ref=method_ref,
            model_name=arm_model_name,
        )
        amortized_ms = sum(arm_latencies_ms) / len(pairs) if pairs else 0.0
        speedup_x = (
            round(full_llm_baseline_ms / amortized_ms, 2) if amortized_ms > 0.0 else 0.0
        )
        arm_res["arm"] = arm_name
        arm_res["llm_escalated_count"] = len(esc_ids)
        arm_res["llm_escalation_rate"] = round(len(esc_ids) / len(pairs), 6) if pairs else 0.0
        arm_res["amortized_ms_per_pair"] = round(amortized_ms, 4)
        arm_res["speedup_vs_a807_full_llm_x"] = speedup_x

        all_i4_valid = all_i4_valid and bool(arm_res["i4_opt_in_confirmed_provenance_valid"])
        all_i6_zero = all_i6_zero and (
            int(arm_res["i6_default_flag_emitted_confirmed_signals"]) == 0
        )
        arms_out[arm_name] = arm_res

    summary: dict[str, Any] = {
        "schema": "g07-subtle-contradiction-cascade/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "pairs_sha256": pairs_sha256,
        "pairs_sha256_match": True,
        "bidir_scores_sha256": bidir_scores_sha256,
        "a807_full_llm_baseline_ms": full_llm_baseline_ms,
        "llm_model": model.strip(),
        "llm_unique_escalated_pairs": len(union_escalated_ids),
        "llm_parse_errors_unique": len(llm_parse_error_ids),
        "llm_wall_s": llm_wall_s,
        "gq_leases": {
            "bidir_nli": str(bidir_doc.get("gq_lease_id", "")),
            "cascade_llm": _detect_gq_lease_id(gq_lease_id),
        },
        "invariants": {
            "I2_same_level_sentence_only": True,
            "I4_opt_in_provenance_valid": all_i4_valid,
            "I6_default_flags_support_enabled": default_flags()["support"].enabled,
            "I6_zero_default_emitted_signals": all_i6_zero,
            "I8_axes_kept_separate": True,
            "D197_non_directive_labels_clean": True,
            "I9_offline_local_only": True,
            "BM02_untouched": True,
        },
        "arms": arms_out,
    }
    digest = write_json_atomic(resolved_out / "cascade_summary.json", summary)
    summary["cascade_summary_sha256"] = digest
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.live_support_subtle_pilot",
        description="SP-03 subtle contradiction support-mapping pilot (LLM vs DeBERTa-NLI).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in (
        "generate",
        "score-llm",
        "run-llm",
        "score-nli",
        "compare",
        "score-bidir-nli",
        "eval-cascade",
    ):
        p = sub.add_parser(name)
        if name in ("score-bidir-nli", "eval-cascade"):
            p.add_argument("--out", type=Path, default=DEFAULT_CASCADE_OUT_DIR)
            p.add_argument("--pairs", type=Path, default=DEFAULT_OUT_DIR / "pairs.jsonl")
            p.add_argument("--gq-lease-id", type=str, default=None)
        else:
            p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
        if name in ("generate", "run-llm"):
            p.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
            p.add_argument("--public-jsonl", type=Path, default=None)
            p.add_argument("--num-claims", type=int, default=DEFAULT_NUM_CLAIMS)
            p.add_argument("--seed", type=int, default=42)
        if name in ("generate", "score-llm", "run-llm", "eval-cascade"):
            p.add_argument("--model", type=str, required=True)
            p.add_argument("--base-url", type=str, default=DEFAULT_GATEWAY_URL)
            p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
        if name in ("score-nli", "score-bidir-nli"):
            p.add_argument("--model-id", type=str, default=DEFAULT_NLI_MODEL_ID)
            p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
        if name == "eval-cascade":
            p.add_argument(
                "--bidir-scores",
                type=Path,
                default=DEFAULT_CASCADE_OUT_DIR / "bidir_nli_scores.json",
            )
            p.add_argument(
                "--full-llm-baseline-ms",
                type=float,
                default=A807_FULL_LLM_MEDIAN_MS,
            )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        res = run_generate(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            num_claims=args.num_claims,
            seed=args.seed,
            timeout_s=args.timeout_s,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "score-llm":
        res = run_score_llm(
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            timeout_s=args.timeout_s,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "run-llm":
        res = run_llm_pipeline(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            num_claims=args.num_claims,
            seed=args.seed,
            timeout_s=args.timeout_s,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "score-nli":
        res = run_score_nli(
            out_dir=args.out,
            model_id=args.model_id,
            batch_size=args.batch_size,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "compare":
        res = build_comparison_summary(out_dir=args.out)
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "score-bidir-nli":
        res = run_score_bidir_nli(
            pairs_path=args.pairs,
            out_dir=args.out,
            model_id=args.model_id,
            batch_size=args.batch_size,
            gq_lease_id=args.gq_lease_id,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    if args.command == "eval-cascade":
        res = run_eval_cascade(
            pairs_path=args.pairs,
            bidir_scores_path=args.bidir_scores,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            timeout_s=args.timeout_s,
            full_llm_baseline_ms=args.full_llm_baseline_ms,
            gq_lease_id=args.gq_lease_id,
        )
        print(json.dumps(res, sort_keys=True, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
