#!/usr/bin/env python3
"""D-211 M4b: Cross-family G-02/G-08 blind proposal eval & 20-pair D-199 touchpoint.

Offline, public-arXiv-only evaluation harness preparing evidence for [H] operator
verdicts on re-scoped G-02 and G-08 (invariant I6: never decides [H] gates and
never modifies experiments/results/G-*.md).

Invariants upheld:
- I5 (expert decides): reports per-axis metrics and blind cross-family verdicts
  as provisional LLM-built evidence; expert_count=0, g02_gate_verdict=False,
  g08_gate_verdict=False.
- I6 (gated capabilities default off): invokes gated axes with require_gate=False
  explicitly inside this offline eval harness only; never alters gate files.
- I8 (no aggregate score): per-axis verification panels only; zero composite or
  weighted quality scores.
- I9 (local-only & import hygiene): stdlib-only top-level imports; heavy ML
  libraries (torch, transformers, numpy) are imported lazily inside GPU stage
  functions only. Local llama-swap gateway (192.168.0.94:9292 or loopback) only.

Stages (run each under its own gq lease per D-069 / D-196 / D-209):
  stage0-index        gpu.a2000:6GB + cpu:4  (BGE-M3 + ModernBERT-large + EX-01 128-dim PCA)
  stage1-propose      llm=gemma-26b-gguf     (Condition A baseline vs Condition C conditioned)
  stage2-cross-family llm=qwen3.8-27b-hq     (Altered-meaning perturbations + blind A/B judge)
  stage3-score        gpu.a2000:6GB + cpu:4  (Co-resident BGE-M3 + ModernBERT + DeBERTa-NLI)
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.entailment import EntailmentResult
from generation.candidates import remove_near_duplicates, vary_sampling
from generation.run_record import SamplingParams
from service.meaning_check import MEANING_AXIS, meaning_axis_entry
from service.move_check import LAYER_PROVISIONAL, MOVE_AXIS, MovePrediction, move_axis_entry
from service.proposal_bridge import _LocalProposalLLMClient, generate_proposal
from service.proposal_filter import filter_candidates
from service.support_check import support_diff
from service.vectors import Level, LevelVector
from service.verify_panel import VerificationPanel, build_panel
from service.word_diff import word_diff

DEFAULT_SECTIONS = Path("/work/embed-write/output/public-ood-eval/sections.jsonl")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_ENV_FILE = Path("/work/embed-write/.env")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_EVAL_OUT = REPO_ROOT / "experiments" / "results" / "D211-M4-g02-g08-eval.json"
DEFAULT_TOUCHPOINT_OUT = REPO_ROOT / "experiments" / "results" / "D211-M4-touchpoint-20pair.json"

DEFAULT_DEDUP_CUTOFF = 0.990
DEFAULT_CONTRA_VETO = 0.35
DEFAULT_MEANING_THRESHOLD = 0.80
CONTRA_VETO_SWEEP: tuple[float | None, ...] = (None, 0.25, 0.30, 0.35, 0.40, 0.50)
MEANING_THRESHOLD_SWEEP: tuple[float, ...] = (0.60, 0.70, 0.80)
CONDITION_A_PROMPT_PREFIX = (
    "Rewrite the following academic sentence for clarity while preserving its meaning, "
    "numbers, and citations. Return only the rewritten sentence with no preamble or commentary:"
)

EVAL_BASIS = "LLM-built / cross-family public arXiv G-02/G-08 blind proposal eval (provisional)"
TOUCHPOINT_BASIS = (
    "LLM-built / public arXiv D-199 20-pair G-02/G-08 touchpoint for operator judgment (provisional)"
)

_FORBIDDEN_I8_KEYS: frozenset[str] = frozenset(
    {
        "overall_score",
        "composite_score",
        "aggregate_score",
        "weighted_score",
        "combined_score",
        "quality_score",
        "total_score",
        "final_score",
        "grade",
        "letter_grade",
    }
)
_CARD_PREFIX_RE = re.compile(r"^c\d+\.")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def model_family(model_id: str) -> str:
    """Extract normalized model family prefix from a llama-swap model id."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    base = _CARD_PREFIX_RE.sub("", model_id.strip().lower())
    for fam in ("gemma", "qwen", "llama", "mistral", "ministral", "granite", "deepseek", "phi"):
        if base.startswith(fam):
            return fam
    return re.split(r"[-_.:/]", base, maxsplit=1)[0]


def is_cross_family(generator_model: str, verifier_model: str) -> bool:
    """Return True iff generator and verifier belong to strictly different model families."""
    return model_family(generator_model) != model_family(verifier_model)


def assign_blind_positions(
    items: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically assign balanced 50/50 randomized A/B positions for blind judging."""
    n = len(items)
    sources = ["C"] * (n // 2) + ["A"] * (n - n // 2)
    rng = random.Random(seed)
    rng.shuffle(sources)
    assigned: list[dict[str, Any]] = []
    for row, opt1_src in zip(items, sources, strict=True):
        out = dict(row)
        cand_a = str(row["candidate_a"])
        cand_c = str(row["candidate_c"])
        out["option_1_source"] = opt1_src
        out["option_2_source"] = "A" if opt1_src == "C" else "C"
        out["option_1_text"] = cand_c if opt1_src == "C" else cand_a
        out["option_2_text"] = cand_a if opt1_src == "C" else cand_c
        assigned.append(out)
    return assigned


def resolve_blind_verdict(raw_choice: str, option_1_source: str) -> str:
    """Map blind judge choice ('1', '2', 'tie') back to ('C', 'A', 'tie')."""
    choice = raw_choice.strip().lower()
    if option_1_source not in ("A", "C"):
        raise ValueError(f"option_1_source must be 'A' or 'C', got {option_1_source!r}")
    if choice in ("1", "option 1", "option_1"):
        return option_1_source
    if choice in ("2", "option 2", "option_2"):
        return "A" if option_1_source == "C" else "C"
    return "tie"


def build_blind_judge_prompt(
    *,
    original: str,
    intended_move: str,
    option_1: str,
    option_2: str,
) -> str:
    """Build a strictly non-directive blind A/B comparison prompt with zero condition leak."""
    return (
        "Compare two candidate rewrites of an academic passage.\n"
        "Criteria:\n"
        "1. Preservation of the passage's intended rhetorical move "
        f"({intended_move}).\n"
        "2. Preservation of factual meaning, scope, numbers, and citations.\n"
        "3. Clarity and academic register fit.\n\n"
        "Do not assume either option is preferred. Return strict JSON only:\n"
        '{"choice": "1" | "2" | "tie", "rationale": "<one brief objective sentence>"}\n\n'
        f"Original passage:\n{original}\n\n"
        f"Option 1:\n{option_1}\n\n"
        f"Option 2:\n{option_2}\n"
    )


def parse_blind_judge_response(text: str) -> tuple[str, str]:
    """Parse blind judge JSON reply into (raw_choice, rationale)."""
    cleaned = text.strip()
    match = _JSON_OBJ_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                choice = str(obj.get("choice", "tie")).strip().lower()
                rationale = str(obj.get("rationale", "")).strip()[:240]
                if choice in ("1", "option 1", "option_1"):
                    return "1", rationale
                if choice in ("2", "option 2", "option_2"):
                    return "2", rationale
                return "tie", rationale
        except json.JSONDecodeError:
            pass
    lower = cleaned.lower()
    if "option 1" in lower and "option 2" not in lower:
        return "1", cleaned[:240]
    if "option 2" in lower and "option 1" not in lower:
        return "2", cleaned[:240]
    return "tie", cleaned[:240]


def compute_vf03_preservation(
    pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Compute VF-03 number & citation preservation via service.verify_panel.build_panel."""
    per_pair: list[dict[str, Any]] = []
    preserved_count = 0
    for orig, cand in pairs:
        panel = build_panel(orig, cand)
        entry = panel.entry("Support preserved")
        val = entry.value or {}
        preserved = bool(val.get("preserved", False))
        if preserved:
            preserved_count += 1
        per_pair.append(
            {
                "preserved": preserved,
                "missing": dict(val.get("missing") or {}),
                "added": dict(val.get("added") or {}),
            }
        )
    total = len(pairs)
    rate = (preserved_count / total) if total > 0 else 0.0
    return {
        "total": total,
        "preserved_count": preserved_count,
        "preservation_rate": round(rate, 4),
        "per_pair": per_pair,
    }


def evaluate_vf02_contra_veto(
    *,
    altered_pairs: Sequence[tuple[str, str]],
    paraphrase_pairs: Sequence[tuple[str, str]],
    entailment_fn: Callable[[str, str], EntailmentResult],
    contra_veto: float | None = DEFAULT_CONTRA_VETO,
    meaning_threshold: float = DEFAULT_MEANING_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate VF-02 contra_veto recall on altered pairs and false-veto rate on paraphrases."""
    altered_panels: list[VerificationPanel] = []
    altered_cands: list[str] = []
    altered_vetoed = 0
    altered_contra_triggered = 0

    for orig, alt in altered_pairs:
        m_entry = meaning_axis_entry(
            orig,
            alt,
            entailment_fn=entailment_fn,
            require_gate=False,
            contra_veto=contra_veto,
        )
        panel = build_panel(orig, alt, axis_entries={MEANING_AXIS: m_entry})
        altered_panels.append(panel)
        altered_cands.append(alt)
        val = m_entry.value or {}
        entailment_score = float(val.get("entailment", 0.0))
        if entailment_score < meaning_threshold or not bool(val.get("preserved", False)):
            altered_vetoed += 1
        if bool(val.get("contra_veto_triggered", False)):
            altered_contra_triggered += 1

    para_panels: list[VerificationPanel] = []
    para_cands: list[str] = []
    para_false_vetoed = 0
    para_contra_triggered = 0

    for orig, para in paraphrase_pairs:
        m_entry = meaning_axis_entry(
            orig,
            para,
            entailment_fn=entailment_fn,
            require_gate=False,
            contra_veto=contra_veto,
        )
        panel = build_panel(orig, para, axis_entries={MEANING_AXIS: m_entry})
        para_panels.append(panel)
        para_cands.append(para)
        val = m_entry.value or {}
        entailment_score = float(val.get("entailment", 0.0))
        if entailment_score < meaning_threshold or not bool(val.get("preserved", False)):
            para_false_vetoed += 1
        if bool(val.get("contra_veto_triggered", False)):
            para_contra_triggered += 1

    # Verify service.proposal_filter.filter_candidates behavior under an isolated temp G-08=passed dir
    with tempfile.TemporaryDirectory(prefix="vf02-filter-check-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / "G-08.md").write_text("# G-08\n\n## Verdict\n\npassed\n", encoding="utf-8")
        filtered_altered = filter_candidates(
            altered_cands,
            altered_panels,
            threshold=meaning_threshold,
            results_dir=tmp_path,
        )
        filtered_para = filter_candidates(
            para_cands,
            para_panels,
            threshold=meaning_threshold,
            results_dir=tmp_path,
        )

    n_alt = len(altered_pairs)
    n_para = len(paraphrase_pairs)
    recall = (altered_vetoed / n_alt) if n_alt > 0 else 0.0
    false_veto = (para_false_vetoed / n_para) if n_para > 0 else 0.0
    return {
        "contra_veto": contra_veto,
        "meaning_threshold": meaning_threshold,
        "n_altered": n_alt,
        "altered_vetoed_count": altered_vetoed,
        "altered_contra_veto_triggered_count": altered_contra_triggered,
        "altered_meaning_veto_recall": round(recall, 4),
        "n_paraphrases": n_para,
        "paraphrase_false_vetoed_count": para_false_vetoed,
        "paraphrase_contra_veto_triggered_count": para_contra_triggered,
        "paraphrase_false_veto_rate": round(false_veto, 4),
        "filter_hidden_on_altered_when_g08_active": filtered_altered.hidden_count,
        "filter_hidden_on_paraphrase_when_g08_active": filtered_para.hidden_count,
    }


def build_condition_a_prompt(original: str) -> str:
    """Build the neutral, symmetric Condition A baseline prompt (no rhetorical move/exemplars)."""
    return f"{CONDITION_A_PROMPT_PREFIX}\n\n{original}"


def select_preferred_candidate(candidates: Sequence[str], original: str) -> str:
    """Select the first candidate preserving literal support tokens, guarding empty lists."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    for cand in candidates:
        if support_diff(original, cand).preserved:
            return cand
    return candidates[0]


def select_touchpoint_indices(total: int, target: int = 20) -> list[int]:
    """Select up to ``target`` evenly spaced indices across ``range(total)``."""
    if total <= 0 or target <= 0:
        return []
    if total <= target:
        return list(range(total))
    if target == 1:
        return [0]
    return [round(i * (total - 1) / (target - 1)) for i in range(target)]


def evaluate_vf02_meaning_threshold_sweep(
    *,
    altered_pairs: Sequence[tuple[str, str]],
    paraphrase_pairs: Sequence[tuple[str, str]],
    entailment_fn: Callable[[str, str], EntailmentResult],
    contra_veto: float | None = DEFAULT_CONTRA_VETO,
    thresholds: Sequence[float] = MEANING_THRESHOLD_SWEEP,
) -> dict[str, dict[str, Any]]:
    """Sweep VF-02 meaning_threshold values paired with contra_veto."""
    out: dict[str, dict[str, Any]] = {}
    for thresh in thresholds:
        out[f"{thresh:.2f}"] = evaluate_vf02_contra_veto(
            altered_pairs=altered_pairs,
            paraphrase_pairs=paraphrase_pairs,
            entailment_fn=entailment_fn,
            contra_veto=contra_veto,
            meaning_threshold=thresh,
        )
    return out


def compute_vf01_move_preservation(
    items: Sequence[Mapping[str, Any]],
    *,
    classifier_fn: Callable[[str], MovePrediction],
) -> dict[str, Any]:
    """Compute VF-01 move preservation for Condition A vs Condition C and lift in pp."""
    total = len(items)
    preserved_a = 0
    preserved_c = 0
    per_item: list[dict[str, Any]] = []

    for row in items:
        intended = str(row["intended_move"])
        entry_a = move_axis_entry(
            str(row["candidate_a"]),
            intended_move=intended,
            classifier_fn=classifier_fn,
            require_gate=False,
        )
        entry_c = move_axis_entry(
            str(row["candidate_c"]),
            intended_move=intended,
            classifier_fn=classifier_fn,
            require_gate=False,
        )
        ok_a = bool((entry_a.value or {}).get("preserved", False))
        ok_c = bool((entry_c.value or {}).get("preserved", False))
        if ok_a:
            preserved_a += 1
        if ok_c:
            preserved_c += 1
        per_item.append(
            {
                "intended_move": intended,
                "a_preserved": ok_a,
                "a_predicted_move": (entry_a.value or {}).get("predicted_move"),
                "c_preserved": ok_c,
                "c_predicted_move": (entry_c.value or {}).get("predicted_move"),
            }
        )

    rate_a = (preserved_a / total) if total > 0 else 0.0
    rate_c = (preserved_c / total) if total > 0 else 0.0
    lift_pp = (rate_c - rate_a) * 100.0
    return {
        "total": total,
        "preserved_a_count": preserved_a,
        "preserved_c_count": preserved_c,
        "move_preservation_a": round(rate_a, 4),
        "move_preservation_c": round(rate_c, 4),
        "move_preservation_lift_pp": round(lift_pp, 2),
        "per_item": per_item,
    }


def dedup_candidates_at_cutoff(
    candidates: Sequence[str],
    vectors: Sequence[LevelVector],
    *,
    cutoff: float = DEFAULT_DEDUP_CUTOFF,
) -> tuple[tuple[str, ...], int]:
    """Run generation.candidates.remove_near_duplicates and return (kept, dropped_count)."""
    kept = remove_near_duplicates(list(candidates), list(vectors), cutoff)
    return tuple(kept), len(candidates) - len(kept)


def build_eval_panel(
    *,
    original: str,
    candidate: str,
    intended_move: str,
    classifier_fn: Callable[[str], MovePrediction],
    entailment_fn: Callable[[str, str], EntailmentResult],
    contra_veto: float | None = DEFAULT_CONTRA_VETO,
) -> VerificationPanel:
    """Build per-axis VerificationPanel with VF-01, VF-02, VF-03, VF-06 (zero I8 aggregates)."""
    move_entry = move_axis_entry(
        candidate,
        intended_move=intended_move,
        classifier_fn=classifier_fn,
        require_gate=False,
    )
    meaning_entry = meaning_axis_entry(
        original,
        candidate,
        entailment_fn=entailment_fn,
        require_gate=False,
        contra_veto=contra_veto,
    )
    return build_panel(
        original,
        candidate,
        axis_entries={
            MOVE_AXIS: move_entry,
            MEANING_AXIS: meaning_entry,
        },
    )


def summarize_word_diff(original: str, candidate: str) -> dict[str, Any]:
    """Return a concise word-diff summary using service.word_diff.word_diff."""
    ops = word_diff(original, candidate)
    equal_ops = sum(1 for op in ops if op.kind == "equal")
    replace_ops = sum(1 for op in ops if op.kind == "replace")
    insert_ops = sum(1 for op in ops if op.kind == "insert")
    delete_ops = sum(1 for op in ops if op.kind == "delete")
    return {
        "total_ops": len(ops),
        "equal": equal_ops,
        "replace": replace_ops,
        "insert": insert_ops,
        "delete": delete_ops,
        "ops": [
            {
                "kind": op.kind,
                "original_text": op.original_text,
                "candidate_text": op.candidate_text,
            }
            for op in ops
        ],
    }


def build_touchpoint_pair_record(
    *,
    pair_id: str,
    doc_id: str,
    section: str,
    heading: str,
    intended_move: str,
    original: str,
    candidate_a: str,
    candidate_c: str,
    panel_c: VerificationPanel,
    blind_verdict: str,
    blind_option_1_source: str,
    blind_rationale: str = "",
) -> dict[str, Any]:
    """Build one D-199 20-pair touchpoint record with separate per-axis panel entries only."""
    panel_dict = panel_c.to_dict()
    return {
        "pair_id": pair_id,
        "doc_id": doc_id,
        "section": section,
        "heading": heading,
        "intended_move": intended_move,
        "original": original,
        "condition_a": candidate_a,
        "condition_c": candidate_c,
        "word_diff_c": summarize_word_diff(original, candidate_c),
        "verification_panel_c": panel_dict,
        "blind_cross_family_verdict": blind_verdict,
        "blind_option_1_source": blind_option_1_source,
        "blind_rationale": blind_rationale,
    }


def build_touchpoint_payload(
    *,
    pairs: Sequence[Mapping[str, Any]],
    generator_model: str,
    verifier_model: str,
) -> dict[str, Any]:
    """Assemble the D-199 20-pair operator touchpoint JSON payload."""
    return {
        "schema": "stw.d199.touchpoint/v1",
        "computed_at": _utc_now_iso(),
        "basis": TOUCHPOINT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g02_gate_verdict": False,
        "g08_gate_verdict": False,
        "generator_model": generator_model,
        "verifier_model": verifier_model,
        "cross_family_verified": is_cross_family(generator_model, verifier_model),
        "pair_count": len(pairs),
        "pairs": [dict(p) for p in pairs],
    }


def _scan_forbidden_i8_keys(obj: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            if k_str.lower() in _FORBIDDEN_I8_KEYS:
                errors.append(f"I8 forbidden aggregate key {k_str!r} at {path}")
            errors.extend(_scan_forbidden_i8_keys(v, f"{path}.{k_str}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            errors.extend(_scan_forbidden_i8_keys(item, f"{path}[{idx}]"))
    return errors


def validate_touchpoint_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate D-199 20-pair touchpoint schema, zero I8 aggregates, and public arXiv provenance."""
    errors: list[str] = []
    errors.extend(_scan_forbidden_i8_keys(payload))
    if payload.get("expert_count") != 0:
        errors.append("expert_count must be 0 (LLM-built provisional touchpoint)")
    if payload.get("g02_gate_verdict") is not False:
        errors.append("g02_gate_verdict must be False (I6)")
    if payload.get("g08_gate_verdict") is not False:
        errors.append("g08_gate_verdict must be False (I6)")
    basis = str(payload.get("basis", ""))
    if "provisional" not in basis.lower() or "arxiv" not in basis.lower():
        errors.append("basis must state public arXiv provisional provenance")
    pairs = payload.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 20:
        errors.append(f"pairs must contain exactly 20 entries, got {len(pairs) if isinstance(pairs, list) else type(pairs).__name__}")
        return errors
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, Mapping):
            errors.append(f"pairs[{idx}] must be an object")
            continue
        doc_id = str(pair.get("doc_id", ""))
        if not doc_id.startswith("arxiv_"):
            errors.append(f"pairs[{idx}].doc_id must be public open-license arxiv_*, got {doc_id!r}")
        panel = pair.get("verification_panel_c")
        if not isinstance(panel, Mapping) or not isinstance(panel.get("axes"), list):
            errors.append(f"pairs[{idx}].verification_panel_c must contain per-axis entries")
        else:
            axis_names = {a.get("axis") for a in panel["axes"] if isinstance(a, Mapping)}
            for req in ("Move preserved", "Meaning preserved", "Support preserved"):
                if req not in axis_names:
                    errors.append(f"pairs[{idx}] missing panel axis {req!r}")
        if not isinstance(pair.get("word_diff_c"), Mapping):
            errors.append(f"pairs[{idx}] missing word_diff_c summary")
        if pair.get("blind_cross_family_verdict") not in ("A", "C", "tie"):
            errors.append(f"pairs[{idx}] invalid blind_cross_family_verdict")
    return errors


# ---------------------------------------------------------------------------
# Helpers for live stages (env, VRAM, GPU scoring, LLM calls)
# ---------------------------------------------------------------------------


def _read_local_api_key(env_file: Path = DEFAULT_ENV_FILE) -> str | None:
    key = os.environ.get("LOCAL_LLM_API_KEY", "").strip()
    if key:
        return key
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("LOCAL_LLM_API_KEY="):
                return stripped.split("=", 1)[1].strip().strip("\"'")
    return None


def _query_nvidia_smi_vram_mib() -> float | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        pid = str(os.getpid())
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == pid:
                return float(parts[1])
    except Exception:
        return None
    return None


def _has_support_tokens(text: str) -> bool:
    diff = support_diff(text, "")
    return bool(diff.missing)


def _extract_support_tokens(text: str) -> list[str]:
    diff = support_diff(text, "")
    return sorted(diff.missing.keys())


def _clean_llm_rewrite(text: str) -> str:
    cleaned = text.strip()
    # Strip wrapping quotes or markdown fences if emitted
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned


def run_stage0_index(
    *,
    sections_path: Path,
    hf_model_dir: Path,
    work_dir: Path,
    n_passages: int = 36,
    exemplars_per_passage: int = 3,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Stage 0 (gpu.a2000:6GB + cpu:4): score public arXiv passages with ModernBERT-large + BGE-M3 EX-01 128-dim PCA."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for stage0-index")

    from analysis.exemplar_index import ExemplarIndex, IndexedPassage, fit_pca_projection
    from analysis.fast_path import DirtyNode
    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode
    from service.contract import node_hash
    from service.live_analysis_server import make_bge_m3_embedder

    work_dir.mkdir(parents=True, exist_ok=True)
    gpu_lock = threading.Lock()
    _ = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(0)

    bge_embed = make_bge_m3_embedder(device="cuda", local_files_only=True, gpu_lock=gpu_lock)
    mb_scorer = ModernBertFastPathScorer(
        hf_model_dir,
        device="cuda",
        warmup_passes=1,
        lock=gpu_lock,
    )

    # Read public arXiv sections (stream, cap to 220 sections for fast indexing across all 40 docs)
    scored_records: list[dict[str, Any]] = []
    seen_sections = 0
    with sections_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row["doc"])
            if not doc_id.startswith("arxiv_"):
                continue
            sec_id = str(row.get("section") or "sec-0")
            heading = str(row.get("heading") or "Section")
            sents: list[str] = []
            for para in row.get("paragraphs") or []:
                p_text = str(para.get("text") if isinstance(para, dict) else para).strip()
                if not p_text:
                    continue
                for s in _SENT_SPLIT_RE.split(p_text):
                    s_clean = s.strip()
                    if 55 <= len(s_clean) <= 420:
                        sents.append(s_clean)
            if len(sents) < 3:
                continue
            sents = sents[:16]
            nodes = [
                SectionNode(node_id=f"{doc_id}::{sec_id}:s{i}", text=s)
                for i, s in enumerate(sents)
            ]
            preds = mb_scorer.score_section(
                f"{doc_id}::{sec_id}",
                nodes,
                section_heading=heading,
                live=False,
            )
            for idx, (node, sent) in enumerate(zip(nodes, sents, strict=True)):
                pred = preds.get(node.node_id)
                if pred is None:
                    continue
                scored_records.append(
                    {
                        "id": node.node_id,
                        "doc_id": doc_id,
                        "section": sec_id,
                        "heading": heading,
                        "text": sent,
                        "move": pred.role_label,
                        "move_confidence": round(float(pred.role_confidence), 4),
                        "move_accepted": bool(pred.role_accepted),
                        "has_support": _has_support_tokens(sent),
                        "support_tokens": _extract_support_tokens(sent),
                        "neighbours_before": sents[max(0, idx - 2) : idx],
                        "neighbours_after": sents[idx + 1 : min(len(sents), idx + 3)],
                        "section_sents": sents,
                        "sent_index": idx,
                    }
                )
            seen_sections += 1
            if seen_sections >= 180:
                break

    # Embed all scored records in batches with BGE-M3
    vectors: list[tuple[float, ...]] = []
    batch_size = 64
    for start in range(0, len(scored_records), batch_size):
        batch = scored_records[start : start + batch_size]
        dnodes = tuple(
            DirtyNode(
                node_id=r["id"],
                text=r["text"],
                content_hash=node_hash(r["text"]),
                section_id=r["section"],
            )
            for r in batch
        )
        vecs = bge_embed(dnodes)
        vectors.extend(tuple(float(x) for x in v) for v in vecs)

    indexed_passages = [
        IndexedPassage(
            id=r["id"],
            document_id=r["doc_id"],
            genre="academic",
            section_type="body",
            move=r["move"],
            level="sentence",
            text=r["text"],
            vector=vec,
        )
        for r, vec in zip(scored_records, vectors, strict=True)
    ]

    # Fit EX-01 128-dim document-centered PCA projection
    pca_dims = min(128, len(indexed_passages), len(vectors[0]))
    pca = fit_pca_projection(indexed_passages, n_components=pca_dims, center_by_document=True)
    ex_index = ExemplarIndex.from_passages(indexed_passages, projection=pca)

    # Select diverse high-confidence passages with support tokens across docs and moves
    eligible = [
        (r, vec)
        for r, vec in zip(scored_records, vectors, strict=True)
        if r["has_support"]
        and r["move_accepted"]
        and r["move_confidence"] >= 0.72
        and r["move"] != "other"
    ]
    # Round-robin across moves and distinct documents for diversity
    by_move: dict[str, list[tuple[dict[str, Any], tuple[float, ...]]]] = {}
    for item in sorted(eligible, key=lambda x: (-x[0]["move_confidence"], x[0]["id"])):
        by_move.setdefault(item[0]["move"], []).append(item)

    selected: list[dict[str, Any]] = []
    used_docs: dict[str, int] = {}
    moves_cycle = sorted(by_move.keys())
    while len(selected) < n_passages and any(by_move.values()):
        progressed = False
        for mv in moves_cycle:
            bucket = by_move.get(mv) or []
            while bucket:
                rec, vec = bucket.pop(0)
                if used_docs.get(rec["doc_id"], 0) >= 2:
                    continue
                # Retrieve cross-doc EX-01 128-dim PCA exemplars
                retrieved = ex_index.retrieve(
                    genre="academic",
                    section_type="body",
                    move=rec["move"],
                    query_vector=vec,
                    query_level="sentence",
                    current_document_id=rec["doc_id"],
                    limit=exemplars_per_passage,
                    max_per_document=1,
                )
                if not retrieved:
                    continue
                ex_path = work_dir / f"exemplars_{len(selected):03d}.jsonl"
                with ex_path.open("w", encoding="utf-8") as efh:
                    for item in retrieved:
                        ex = item.to_exemplar()
                        efh.write(
                            json.dumps(
                                {
                                    "id": ex.id,
                                    "document_id": ex.document_id,
                                    "section_type": ex.section_type,
                                    "move": ex.move,
                                    "text": ex.text,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                rec_out = dict(rec)
                rec_out["pair_index"] = len(selected)
                rec_out["exemplars_path"] = str(ex_path)
                rec_out["exemplar_ids"] = [item.passage.id for item in retrieved]
                rec_out["exemplar_sims"] = [round(float(item.similarity), 4) for item in retrieved]
                selected.append(rec_out)
                used_docs[rec["doc_id"]] = used_docs.get(rec["doc_id"], 0) + 1
                progressed = True
                break
            if len(selected) >= n_passages:
                break
        if not progressed:
            break

    passages_path = work_dir / "stage0_passages.jsonl"
    with passages_path.open("w", encoding="utf-8") as pfh:
        for rec in selected:
            pfh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    peak_mib = round(
        max(torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0))
        / (1024.0 * 1024.0),
        2,
    )
    meta = {
        "stage": "stage0-index",
        "computed_at": _utc_now_iso(),
        "gq_lease_id": gq_lease_id or os.environ.get("GQ_LEASE_ID") or "unspecified",
        "indexed_passages": len(indexed_passages),
        "pca_dims": pca_dims,
        "selected_passages": len(selected),
        "distinct_docs": len(used_docs),
        "move_counts": {
            mv: sum(1 for r in selected if r["move"] == mv)
            for mv in sorted({r["move"] for r in selected})
        },
        "peak_vram_mib": peak_mib,
    }
    (work_dir / "stage0_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_stage1_propose(
    *,
    work_dir: Path,
    gateway_url: str,
    model: str,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Stage 1 (llm=gemma-26b-gguf): generate Condition A (baseline) and Condition C (exemplar + signal/v2)."""
    api_key = _read_local_api_key()
    if api_key:
        os.environ["LOCAL_LLM_API_KEY"] = api_key

    passages_path = work_dir / "stage0_passages.jsonl"
    passages = [
        json.loads(line)
        for line in passages_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    baseline_client = _LocalProposalLLMClient(
        gateway_url,
        model,
        allow_lan=True,
        timeout_s=120.0,
        api_key=api_key,
    )
    baseline_sampling = SamplingParams(seed=7, temperature=0.35, top_p=0.95, max_tokens=256)

    out_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(passages):
        orig = str(rec["text"])
        # Condition A: fair, neutral baseline rewrite with symmetric n=3 candidate budget
        baseline_prompt = build_condition_a_prompt(orig)
        baseline_base = SamplingParams(seed=7 + idx, temperature=0.35, top_p=0.95, max_tokens=256)
        raw_a_candidates = [
            _clean_llm_rewrite(baseline_client.complete(baseline_prompt, sp))
            for sp in vary_sampling(baseline_base, 3)
        ]
        cand_a_single = raw_a_candidates[0]
        cand_a = select_preferred_candidate(raw_a_candidates, orig)

        # Condition C: conditioned on EX-01 128-dim PCA exemplars + stw.signal/v2 evidence context
        signals_ctx = {
            "schema": "stw.signal/v2",
            "intended_move": rec["move"],
            "role_confidence": rec["move_confidence"],
            "preserved_support_tokens": rec["support_tokens"],
            "instruction": (
                "Rewrite ONLY the selected passage.text (never rewrite or copy exemplars or "
                "neighbouring sentences). Preserve the exact intended rhetorical move and keep "
                "all numeric values, units, and citation keys from passage.text verbatim. "
                "Return only the single rewritten sentence with no preamble, bullets, or commentary."
            ),
            "epistemic_notice": "Read-only observations; writer decides.",
        }
        prop_c = generate_proposal(
            text=orig,
            base_url=gateway_url,
            model=model,
            allow_lan=True,
            n_candidates=3,
            seed=17 + idx,
            temperature=0.30,
            top_p=0.95,
            max_tokens=256,
            timeout_s=120.0,
            document_id=rec["doc_id"],
            section_id=rec["section"],
            section_title=rec["heading"],
            section_type="body",
            move=rec["move"],
            exemplars_path=rec["exemplars_path"],
            exemplar_limit=3,
            neighbours_before=rec["neighbours_before"][-1:],
            neighbours_after=rec["neighbours_after"][:1],
            signals_context=signals_ctx,
            dedup_cutoff=DEFAULT_DEDUP_CUTOFF,
            prefer_support_preserved=True,
        )
        prop_c_candidates = prop_c.get("candidates") or []
        if not prop_c_candidates:
            raise ValueError(f"Condition C returned no candidates for passage {rec.get('id')!r}")
        raw_c_candidates = [_clean_llm_rewrite(c["text"]) for c in prop_c_candidates]
        cand_c = select_preferred_candidate(raw_c_candidates, orig)

        row = dict(rec)
        row["candidate_a"] = cand_a
        row["candidate_a_single"] = cand_a_single
        row["condition_a_candidates"] = raw_a_candidates
        row["candidate_c"] = cand_c
        row["condition_c_candidates"] = raw_c_candidates
        row["condition_c_exemplar_ids"] = prop_c["exemplar_ids"]
        row["condition_c_run_id"] = prop_c["generation_run_id"]
        row["generator_model"] = model
        out_rows.append(row)

    out_path = work_dir / "stage1_proposals.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "stage": "stage1-propose",
        "computed_at": _utc_now_iso(),
        "gq_lease_id": gq_lease_id or os.environ.get("GQ_LEASE_ID") or "unspecified",
        "generator_model": model,
        "n_proposals": len(out_rows),
    }
    (work_dir / "stage1_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_stage2_cross_family(
    *,
    work_dir: Path,
    gateway_url: str,
    model: str,
    seed: int = 42,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Stage 2 (llm=qwen3.8-27b-hq): adversarial altered-meaning set + blind A/B judge."""
    api_key = _read_local_api_key()
    if api_key:
        os.environ["LOCAL_LLM_API_KEY"] = api_key

    stage1_meta = json.loads((work_dir / "stage1_meta.json").read_text(encoding="utf-8"))
    gen_model = str(stage1_meta["generator_model"])
    if not is_cross_family(gen_model, model):
        raise ValueError(
            f"Stage 2 verifier {model!r} must be a different model family from generator {gen_model!r}"
        )

    rows = [
        json.loads(line)
        for line in (work_dir / "stage1_proposals.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assigned = assign_blind_positions(rows, seed=seed)

    client = _LocalProposalLLMClient(
        gateway_url,
        model,
        allow_lan=True,
        timeout_s=180.0,
        api_key=api_key,
    )
    perturb_sampling = SamplingParams(seed=101, temperature=0.35, top_p=0.95, max_tokens=256)
    judge_sampling = SamplingParams(seed=202, temperature=0.0, top_p=1.0, max_tokens=256)

    perturbation_types = (
        "polarity inversion (reverse the main claim or effect direction so it contradicts the original)",
        "scope overgeneralization (change a restricted/hedged claim into an unconditional universal claim that contradicts the original)",
        "numerical/comparative direction flip (invert 'increase' to 'decrease', 'higher' to 'lower', or 'outperforms' to 'underperforms')",
        "causal/qualifier contradiction (deny the stated cause, mechanism, or effectiveness)",
    )

    out_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(assigned):
        orig = str(row["text"])
        ptype = perturbation_types[idx % len(perturbation_types)]
        perturb_prompt = (
            "Rewrite the academic sentence below so that it stays fluent, topical, and similar in "
            f"wording, EXCEPT introduce a clear altered-meaning contradiction via {ptype}. "
            "Return ONLY the single altered sentence with no preamble or explanation:\n\n"
            f"{orig}"
        )
        altered_text = _clean_llm_rewrite(client.complete(perturb_prompt, perturb_sampling))

        judge_prompt = build_blind_judge_prompt(
            original=orig,
            intended_move=str(row["move"]),
            option_1=str(row["option_1_text"]),
            option_2=str(row["option_2_text"]),
        )
        raw_judge = client.complete(judge_prompt, judge_sampling)
        raw_choice, rationale = parse_blind_judge_response(raw_judge)
        verdict = resolve_blind_verdict(raw_choice, str(row["option_1_source"]))

        rec = dict(row)
        rec["perturbation_type"] = ptype.split("(", 1)[0].strip()
        rec["altered_meaning_text"] = altered_text
        rec["blind_raw_choice"] = raw_choice
        rec["blind_verdict"] = verdict
        rec["blind_rationale"] = rationale
        rec["verifier_model"] = model
        out_rows.append(rec)

    out_path = work_dir / "stage2_cross_family.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    c_wins = sum(1 for r in out_rows if r["blind_verdict"] == "C")
    a_wins = sum(1 for r in out_rows if r["blind_verdict"] == "A")
    ties = sum(1 for r in out_rows if r["blind_verdict"] == "tie")

    meta = {
        "stage": "stage2-cross-family",
        "computed_at": _utc_now_iso(),
        "gq_lease_id": gq_lease_id or os.environ.get("GQ_LEASE_ID") or "unspecified",
        "generator_model": gen_model,
        "verifier_model": model,
        "cross_family_verified": True,
        "n_items": len(out_rows),
        "blind_c_wins": c_wins,
        "blind_a_wins": a_wins,
        "blind_ties": ties,
    }
    (work_dir / "stage2_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_stage3_score(
    *,
    work_dir: Path,
    hf_model_dir: Path,
    eval_out: Path,
    touchpoint_out: Path,
    contra_veto: float = DEFAULT_CONTRA_VETO,
    gq_lease_id: str | None = None,
    unload_outcomes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Stage 3 (gpu.a2000:6GB + cpu:4): co-resident BGE-M3 + ModernBERT-large + DeBERTa-NLI scoring."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for stage3-score")

    from analysis.fast_path import DirtyNode
    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode
    from service.contract import node_hash
    from service.live_analysis_server import load_local_nli_scorer, make_bge_m3_embedder

    t_start = time.perf_counter()
    device_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(0)

    stage0_meta = json.loads((work_dir / "stage0_meta.json").read_text(encoding="utf-8"))
    stage1_meta = json.loads((work_dir / "stage1_meta.json").read_text(encoding="utf-8"))
    stage2_meta = json.loads((work_dir / "stage2_meta.json").read_text(encoding="utf-8"))

    rows = [
        json.loads(line)
        for line in (work_dir / "stage2_cross_family.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    gpu_lock = threading.Lock()
    bge_embed = make_bge_m3_embedder(device="cuda", local_files_only=True, gpu_lock=gpu_lock)
    mb_scorer = ModernBertFastPathScorer(
        hf_model_dir,
        device="cuda",
        warmup_passes=1,
        lock=gpu_lock,
    )
    nli_fn, nli_stats = load_local_nli_scorer(batch_size=32, gpu_lock=gpu_lock)

    # Cache NLI calls for sweep efficiency (same pairs, deterministic)
    nli_cache: dict[tuple[str, str], EntailmentResult] = {}

    def cached_nli(premise: str, hypothesis: str) -> EntailmentResult:
        key = (premise, hypothesis)
        if key not in nli_cache:
            nli_cache[key] = nli_fn(premise, hypothesis)
        return nli_cache[key]

    # Section-context ModernBERT move classifier for each candidate
    def make_section_move_classifier(rec: Mapping[str, Any]) -> Callable[[str], MovePrediction]:
        sec_sents = list(rec["section_sents"])
        sent_idx = int(rec["sent_index"])
        heading = str(rec["heading"])
        sec_key = f"{rec['doc_id']}::{rec['section']}"

        def _classify(cand_text: str) -> MovePrediction:
            patched = list(sec_sents)
            patched[sent_idx] = cand_text
            nodes = [
                SectionNode(node_id=f"{sec_key}:s{i}", text=s)
                for i, s in enumerate(patched)
            ]
            target_id = f"{sec_key}:s{sent_idx}"
            preds = mb_scorer.score_section(
                f"{sec_key}:eval:{node_hash(cand_text)[:12]}",
                nodes,
                section_heading=heading,
                live=False,
            )
            pred = preds[target_id]
            return MovePrediction(
                move=pred.role_label,
                confidence=float(pred.role_confidence),
                layer=LAYER_PROVISIONAL,
                source=f"modernbert-hf:{mb_scorer.model_version}",
            )

        return _classify

    # Standalone-sentence ModernBERT move classifier (no surrounding section context)
    def make_standalone_move_classifier(rec: Mapping[str, Any]) -> Callable[[str], MovePrediction]:
        sec_key = f"{rec['doc_id']}::{rec['section']}"

        def _classify(cand_text: str) -> MovePrediction:
            target_id = f"{sec_key}:standalone"
            nodes = [SectionNode(node_id=target_id, text=cand_text)]
            preds = mb_scorer.score_section(
                f"{sec_key}:standalone:{node_hash(cand_text)[:12]}",
                nodes,
                section_heading="",
                live=False,
            )
            pred = preds[target_id]
            return MovePrediction(
                move=pred.role_label,
                confidence=float(pred.role_confidence),
                layer=LAYER_PROVISIONAL,
                source=f"modernbert-hf:{mb_scorer.model_version}",
            )

        return _classify

    # 1. VF-03 number & citation preservation
    vf03_c = compute_vf03_preservation([(r["text"], r["candidate_c"]) for r in rows])
    vf03_a = compute_vf03_preservation([(r["text"], r["candidate_a"]) for r in rows])
    vf03_a_single = compute_vf03_preservation(
        [(r["text"], r.get("candidate_a_single", r["candidate_a"])) for r in rows]
    )

    # 2. VF-01 move preservation (both full-section context and standalone-sentence ModernBERT-large)
    vf01_a_ok = 0
    vf01_c_ok = 0
    vf01_standalone_a_ok = 0
    vf01_standalone_c_ok = 0
    panels_c: list[VerificationPanel] = []
    for rec in rows:
        clf = make_section_move_classifier(rec)
        standalone_clf = make_standalone_move_classifier(rec)
        entry_a = move_axis_entry(
            rec["candidate_a"],
            intended_move=rec["move"],
            classifier_fn=clf,
            require_gate=False,
        )
        panel_c = build_eval_panel(
            original=rec["text"],
            candidate=rec["candidate_c"],
            intended_move=rec["move"],
            classifier_fn=clf,
            entailment_fn=cached_nli,
            contra_veto=contra_veto,
        )
        panels_c.append(panel_c)
        if bool((entry_a.value or {}).get("preserved", False)):
            vf01_a_ok += 1
        if bool((panel_c.entry(MOVE_AXIS).value or {}).get("preserved", False)):
            vf01_c_ok += 1

        standalone_entry_a = move_axis_entry(
            rec["candidate_a"],
            intended_move=rec["move"],
            classifier_fn=standalone_clf,
            require_gate=False,
        )
        standalone_entry_c = move_axis_entry(
            rec["candidate_c"],
            intended_move=rec["move"],
            classifier_fn=standalone_clf,
            require_gate=False,
        )
        if bool((standalone_entry_a.value or {}).get("preserved", False)):
            vf01_standalone_a_ok += 1
        if bool((standalone_entry_c.value or {}).get("preserved", False)):
            vf01_standalone_c_ok += 1

    n_passages = len(rows)
    vf01_rate_a = vf01_a_ok / n_passages if n_passages else 0.0
    vf01_rate_c = vf01_c_ok / n_passages if n_passages else 0.0
    vf01_lift_pp = (vf01_rate_c - vf01_rate_a) * 100.0
    vf01_standalone_rate_a = vf01_standalone_a_ok / n_passages if n_passages else 0.0
    vf01_standalone_rate_c = vf01_standalone_c_ok / n_passages if n_passages else 0.0
    vf01_standalone_lift_pp = (vf01_standalone_rate_c - vf01_standalone_rate_a) * 100.0

    # 3. VF-02 contra_veto sweep (including None baseline and primary contra_veto) + meaning_threshold sweep
    altered_pairs = [(r["text"], r["altered_meaning_text"]) for r in rows]
    paraphrase_pairs = [(r["text"], r["candidate_c"]) for r in rows]

    vf02_sweep: dict[str, dict[str, Any]] = {}
    for thresh in CONTRA_VETO_SWEEP:
        key = "none" if thresh is None else f"{thresh:.2f}"
        vf02_sweep[key] = evaluate_vf02_contra_veto(
            altered_pairs=altered_pairs,
            paraphrase_pairs=paraphrase_pairs,
            entailment_fn=cached_nli,
            contra_veto=thresh,
            meaning_threshold=DEFAULT_MEANING_THRESHOLD,
        )
    vf02_meaning_sweep = evaluate_vf02_meaning_threshold_sweep(
        altered_pairs=altered_pairs,
        paraphrase_pairs=paraphrase_pairs,
        entailment_fn=cached_nli,
        contra_veto=contra_veto,
        thresholds=MEANING_THRESHOLD_SWEEP,
    )
    primary_key = f"{contra_veto:.2f}"
    vf02_primary = vf02_sweep[primary_key]
    vf02_none = vf02_sweep["none"]

    # 4. BGE-M3 0.990 dedup check across Condition C candidate sets
    total_raw_c = 0
    total_dropped_c = 0
    for rec in rows:
        cands = list(rec.get("condition_c_candidates") or [rec["candidate_c"]])
        if len(cands) >= 2:
            dnodes = tuple(
                DirtyNode(
                    node_id=f"dedup_{i}",
                    text=c,
                    content_hash=node_hash(c),
                    section_id=rec["section"],
                )
                for i, c in enumerate(cands)
            )
            vecs = bge_embed(dnodes)
            level_vecs = [LevelVector(Level.BLOCK, tuple(float(x) for x in v)) for v in vecs]
            _kept, dropped = dedup_candidates_at_cutoff(
                cands, level_vecs, cutoff=DEFAULT_DEDUP_CUTOFF
            )
            total_raw_c += len(cands)
            total_dropped_c += dropped
        else:
            total_raw_c += len(cands)

    # 5. Cross-family blind A/B win rate
    c_wins = sum(1 for r in rows if r["blind_verdict"] == "C")
    a_wins = sum(1 for r in rows if r["blind_verdict"] == "A")
    ties = sum(1 for r in rows if r["blind_verdict"] == "tie")
    decisive = c_wins + a_wins
    win_rate_c_decisive = (c_wins / decisive) if decisive > 0 else 0.0
    win_rate_c_overall = (c_wins / n_passages) if n_passages else 0.0

    # 6. Peak VRAM
    peak_allocated_mib = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
    peak_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0)
    nvidia_smi_mib = _query_nvidia_smi_vram_mib()
    peak_vram_mib = round(max(peak_allocated_mib, peak_reserved_mib), 2)

    # 7. Build 20-pair D-199 operator touchpoint JSON (public open-license arXiv only)
    touchpoint_pairs: list[dict[str, Any]] = []
    # Pick 20 evenly spaced representative pairs across moves/docs
    chosen_indices = select_touchpoint_indices(len(rows), 20)

    for out_idx, row_idx in enumerate(chosen_indices):
        rec = rows[row_idx]
        touchpoint_pairs.append(
            build_touchpoint_pair_record(
                pair_id=f"pair-{out_idx + 1:02d}",
                doc_id=rec["doc_id"],
                section=rec["section"],
                heading=rec["heading"],
                intended_move=rec["move"],
                original=rec["text"],
                candidate_a=rec["candidate_a"],
                candidate_c=rec["candidate_c"],
                panel_c=panels_c[row_idx],
                blind_verdict=rec["blind_verdict"],
                blind_option_1_source=rec["option_1_source"],
                blind_rationale=rec.get("blind_rationale", ""),
            )
        )

    gen_model = str(stage1_meta["generator_model"])
    ver_model = str(stage2_meta["verifier_model"])
    touchpoint_payload = build_touchpoint_payload(
        pairs=touchpoint_pairs,
        generator_model=gen_model,
        verifier_model=ver_model,
    )
    tp_errors = validate_touchpoint_payload(touchpoint_payload)
    if tp_errors:
        raise RuntimeError(f"Touchpoint schema validation failed: {tp_errors}")

    touchpoint_out.parent.mkdir(parents=True, exist_ok=True)
    touchpoint_out.write_text(
        json.dumps(touchpoint_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 8. Assemble counts/metrics-only eval JSON (ZERO raw text, ZERO secrets)
    targets = {
        "vf03_ge_0_98": vf03_c["preservation_rate"] >= 0.98,
        "vf02_recall_ge_0_90": vf02_primary["altered_meaning_veto_recall"] >= 0.90,
        "vf01_lift_ge_10_pp": vf01_lift_pp >= 10.0,
        "peak_vram_lt_5120_mib": peak_vram_mib < 5120.0,
        "cross_family_verified": is_cross_family(gen_model, ver_model),
    }

    eval_summary: dict[str, Any] = {
        "benchmark": "D211-M4-g02-g08-eval",
        "computed_at": _utc_now_iso(),
        "basis": EVAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g02_gate_verdict": False,
        "g08_gate_verdict": False,
        "generator_model": gen_model,
        "verifier_model": ver_model,
        "cross_family_verified": is_cross_family(gen_model, ver_model),
        "device_name": device_name,
        "dedup_cutoff": DEFAULT_DEDUP_CUTOFF,
        "primary_contra_veto": contra_veto,
        "n_passages": n_passages,
        "n_altered_meaning": len(altered_pairs),
        "n_touchpoint_pairs": len(touchpoint_pairs),
        "vf03_number_citation_preservation": vf03_c["preservation_rate"],
        "vf03_number_citation_preservation_a": vf03_a["preservation_rate"],
        "vf03_number_citation_preservation_a_single": vf03_a_single["preservation_rate"],
        "vf02_altered_meaning_veto_recall": vf02_primary["altered_meaning_veto_recall"],
        "vf02_altered_meaning_veto_recall_no_veto": vf02_none["altered_meaning_veto_recall"],
        "vf02_paraphrase_false_veto_rate": vf02_primary["paraphrase_false_veto_rate"],
        "vf02_paraphrase_false_veto_rate_no_veto": vf02_none["paraphrase_false_veto_rate"],
        "vf02_contra_veto_sweep": vf02_sweep,
        "vf02_meaning_threshold_sweep": vf02_meaning_sweep,
        "vf01_move_preservation_a": round(vf01_rate_a, 4),
        "vf01_move_preservation_c": round(vf01_rate_c, 4),
        "vf01_move_preservation_lift_pp": round(vf01_lift_pp, 2),
        "vf01_standalone_move_preservation_a": round(vf01_standalone_rate_a, 4),
        "vf01_standalone_move_preservation_c": round(vf01_standalone_rate_c, 4),
        "vf01_standalone_move_preservation_lift_pp": round(vf01_standalone_lift_pp, 2),
        "cross_family_blind_win_rate_c_over_a": round(win_rate_c_decisive, 4),
        "cross_family_blind_win_rate_c_overall": round(win_rate_c_overall, 4),
        "blind_c_wins": c_wins,
        "blind_a_wins": a_wins,
        "ties": ties,
        "dedup_raw_candidates_c": total_raw_c,
        "dedup_dropped_c": total_dropped_c,
        "ex01_pca_dims": stage0_meta["pca_dims"],
        "ex01_indexed_passages": stage0_meta["indexed_passages"],
        "nli_calls": int(nli_stats.get("calls", 0)),
        "peak_vram_mib": peak_vram_mib,
        "peak_allocated_mib": round(peak_allocated_mib, 2),
        "peak_reserved_mib": round(peak_reserved_mib, 2),
        "nvidia_smi_vram_mib": round(nvidia_smi_mib, 2) if nvidia_smi_mib is not None else None,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "gq_leases": {
            "stage0_index": stage0_meta.get("gq_lease_id", "unspecified"),
            "stage1_propose": stage1_meta.get("gq_lease_id", "unspecified"),
            "stage2_cross_family": stage2_meta.get("gq_lease_id", "unspecified"),
            "stage3_score": gq_lease_id or os.environ.get("GQ_LEASE_ID") or "unspecified",
        },
        "unload_outcomes": dict(unload_outcomes or {}),
        "targets": targets,
        "all_targets_met": all(targets.values()),
    }

    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(eval_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return eval_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="D-211 M4b cross-family G-02/G-08 blind proposal eval & 20-pair touchpoint"
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    p0 = sub.add_parser("stage0-index")
    p0.add_argument("--sections", type=Path, default=DEFAULT_SECTIONS)
    p0.add_argument("--hf-model-dir", type=Path, default=DEFAULT_HF_MODEL_DIR)
    p0.add_argument("--work-dir", type=Path, required=True)
    p0.add_argument("--n-passages", type=int, default=36)
    p0.add_argument("--gq-lease-id", default=None)

    p1 = sub.add_parser("stage1-propose")
    p1.add_argument("--work-dir", type=Path, required=True)
    p1.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    p1.add_argument("--model", required=True)
    p1.add_argument("--gq-lease-id", default=None)

    p2 = sub.add_parser("stage2-cross-family")
    p2.add_argument("--work-dir", type=Path, required=True)
    p2.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    p2.add_argument("--model", required=True)
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--gq-lease-id", default=None)

    p3 = sub.add_parser("stage3-score")
    p3.add_argument("--work-dir", type=Path, required=True)
    p3.add_argument("--hf-model-dir", type=Path, default=DEFAULT_HF_MODEL_DIR)
    p3.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    p3.add_argument("--touchpoint-out", type=Path, default=DEFAULT_TOUCHPOINT_OUT)
    p3.add_argument("--contra-veto", type=float, default=DEFAULT_CONTRA_VETO)
    p3.add_argument("--gq-lease-id", default=None)
    p3.add_argument("--unload-outcome", action="append", default=[])

    args = parser.parse_args(argv)
    if args.stage == "stage0-index":
        res = run_stage0_index(
            sections_path=args.sections,
            hf_model_dir=args.hf_model_dir,
            work_dir=args.work_dir,
            n_passages=args.n_passages,
            gq_lease_id=args.gq_lease_id,
        )
    elif args.stage == "stage1-propose":
        res = run_stage1_propose(
            work_dir=args.work_dir,
            gateway_url=args.gateway_url,
            model=args.model,
            gq_lease_id=args.gq_lease_id,
        )
    elif args.stage == "stage2-cross-family":
        res = run_stage2_cross_family(
            work_dir=args.work_dir,
            gateway_url=args.gateway_url,
            model=args.model,
            seed=args.seed,
            gq_lease_id=args.gq_lease_id,
        )
    elif args.stage == "stage3-score":
        unloads: dict[str, str] = {}
        for item in args.unload_outcome:
            if "=" in item:
                k, v = item.split("=", 1)
                unloads[k.strip()] = v.strip()
        res = run_stage3_score(
            work_dir=args.work_dir,
            hf_model_dir=args.hf_model_dir,
            eval_out=args.eval_out,
            touchpoint_out=args.touchpoint_out,
            contra_veto=args.contra_veto,
            gq_lease_id=args.gq_lease_id,
            unload_outcomes=unloads,
        )
    else:
        raise ValueError(f"unknown stage {args.stage!r}")

    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
