#!/usr/bin/env python3
"""D-211 M3b 4-perturbation cross-family public arXiv benchmark & 15-pair D-199 touchpoint.

Three-stage offline benchmark using public open-license arXiv text only
(``/work/embed-write/output/public-ood-eval/sections.jsonl``, filtered to ``source == "arxiv"``):

1. ``generate`` (plain ``llm=gemma-26b-gguf`` gq lease): generates 48 perturbed
   cross-section claim pairs (12 each of ``scope_shift``, ``causal_shift``,
   ``qualifier_conflict``, ``direct_contradiction``) + 48 ``entailed_paraphrase``
   pairs from public arXiv claim sentences, plus extracts 15 clean public arXiv docs.
2. ``score-fast`` (``gpu.a2000:6GB`` + ``cpu:4`` gq lease per D-209): scores all
   labeled pairs and clean-doc cross-section pairs with real BGE-M3 embeddings and
   bidirectional DeBERTa-NLI, and filters neutral/borderline candidates via
   ``analysis.consistency_cascade.select_cascade_candidates``.
3. ``verify-cascade`` (plain ``llm=qwen3.8-27b-hq`` cross-family gq lease): runs
   ``analysis.consistency_cascade.run_consistency_cascade`` on escalated candidates,
   computes honest D-211 M3 metrics, and writes:
   - ``experiments/results/D211-M3-cascade-bench.json`` (counts/metrics-only)
   - ``experiments/results/D211-M3-touchpoint-15pair.json`` (15-pair D-199 public arXiv touchpoint)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.consistency_cascade import (
    CONFLICT_LABELS,
    CascadeCandidate,
    CascadeUnit,
    DEFAULT_AUTO_CONTRADICTION_THRESHOLD,
    DEFAULT_MAX_PAIRS_PER_DOC,
    DEFAULT_MIN_SIMILARITY,
    run_consistency_cascade,
    select_cascade_candidates,
)
from analysis.fast_path import DirtyNode
from analysis.live_slow_review import DEFAULT_GATEWAY_URL, LocalGatewayClient

DEFAULT_SECTIONS_JSONL = Path("/work/embed-write/output/public-ood-eval/sections.jsonl")
DEFAULT_WORK_DIR = Path("/work/embed-write/output/d211-m3-bench")
DEFAULT_RESULTS_JSON = REPO_ROOT / "experiments/results/D211-M3-cascade-bench.json"
DEFAULT_TOUCHPOINT_JSON = REPO_ROOT / "experiments/results/D211-M3-touchpoint-15pair.json"

PERTURBATION_SUBTYPES: tuple[str, ...] = (
    "scope_shift",
    "causal_shift",
    "qualifier_conflict",
    "direct_contradiction",
)
ALL_PAIR_CLASSES: tuple[str, ...] = (*PERTURBATION_SUBTYPES, "entailed_paraphrase")

_CLAIM_CUE_RE = re.compile(
    r"\b(?:show|shows|showed|demonstrate|demonstrates|demonstrated|indicate|indicates|"
    r"indicated|find|finds|found|achieve|achieves|achieved|improve|improves|improved|"
    r"reduce|reduces|reduced|increase|increases|increased|outperform|outperforms|"
    r"outperformed|suggest|suggests|suggested|confirm|confirms|confirmed|reveal|"
    r"reveals|revealed|correlate|correlates|correlated|yield|yields|yielded|"
    r"observe|observed|results?|conclude|conclusion|significant|significantly|"
    r"effective|higher|lower|better|faster|larger|smaller)\b",
    re.IGNORECASE,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)


def _model_family(model_name: str) -> str:
    clean = re.sub(r"^c\d+\.", "", model_name.strip().lower())
    for fam in ("gemma", "qwen", "llama", "mistral", "ministral", "granite", "deepseek", "phi"):
        if fam in clean:
            return fam
    return clean.split("-")[0] if clean else "unknown"


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    val = dot / (na * nb)
    return max(-1.0, min(1.0, val)) if math.isfinite(val) else 0.0


def _load_arxiv_docs(sections_jsonl: Path, max_docs: int = 15) -> list[dict[str, Any]]:
    """Load public open-license arXiv docs balanced across domains."""
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    doc_domain: dict[str, str] = {}
    with sections_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("source") != "arxiv":
                continue
            doc_id = str(rec["doc"])
            by_doc[doc_id].append(rec)
            doc_domain[doc_id] = str(rec.get("domain", "arxiv"))

    by_domain: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(by_doc):
        if len(by_doc[doc_id]) >= 3:
            by_domain[doc_domain[doc_id]].append(doc_id)

    selected_ids: list[str] = []
    domains = sorted(by_domain)
    idx = 0
    while len(selected_ids) < max_docs:
        added = False
        for dom in domains:
            if idx < len(by_domain[dom]) and len(selected_ids) < max_docs:
                selected_ids.append(by_domain[dom][idx])
                added = True
        if not added:
            break
        idx += 1

    docs: list[dict[str, Any]] = []
    for doc_id in selected_ids:
        secs = by_doc[doc_id]
        doc_sections: list[dict[str, Any]] = []
        for s_idx, sec in enumerate(secs):
            heading = str(sec.get("heading") or f"Section {s_idx + 1}").strip()
            sec_id = f"sec_{s_idx}"
            sents: list[str] = []
            for par in sec.get("paragraphs", []):
                for sent in par.get("frame", []):
                    st = " ".join(str(sent).split()).strip()
                    if 55 <= len(st) <= 320 and not st.endswith(":"):
                        sents.append(st)
            if sents:
                doc_sections.append(
                    {
                        "section_id": sec_id,
                        "heading": heading,
                        "sentences": sents,
                    }
                )
        if len(doc_sections) >= 2:
            docs.append(
                {
                    "doc_id": doc_id,
                    "domain": doc_domain[doc_id],
                    "sections": doc_sections,
                }
            )
    return docs


def _extract_seed_claims(docs: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Extract distinct public arXiv claim-like sentences distributed across docs."""
    per_doc_pools: list[list[dict[str, Any]]] = []
    for doc in docs:
        pool: list[dict[str, Any]] = []
        for sec in doc["sections"]:
            for s_idx, sent in enumerate(sec["sentences"]):
                if _CLAIM_CUE_RE.search(sent):
                    pool.append(
                        {
                            "doc_id": doc["doc_id"],
                            "domain": doc["domain"],
                            "section_id": sec["section_id"],
                            "section_heading": sec["heading"],
                            "sent_idx": s_idx,
                            "text": sent,
                        }
                    )
        if pool:
            per_doc_pools.append(pool)

    seeds: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    round_idx = 0
    while len(seeds) < count:
        added = False
        for pool in per_doc_pools:
            if round_idx < len(pool) and len(seeds) < count:
                cand = pool[round_idx]
                if cand["text"] not in seen_texts:
                    seen_texts.add(cand["text"])
                    seeds.append(cand)
                    added = True
        if not added:
            break
        round_idx += 1
    return seeds


_GENERATION_INSTRUCTIONS: dict[str, str] = {
    "scope_shift": (
        "Rewrite the sentence as a Conclusion-section claim that introduces a clear SCOPE SHIFT "
        "(over-generalizing a subset/condition to all cases, or narrowing a universal result to only "
        "a small subset) while keeping most of the same domain nouns and technical terms so the two "
        "sentences remain closely related in topic."
    ),
    "causal_shift": (
        "Rewrite the sentence as a Discussion-section claim that introduces a clear CAUSAL SHIFT "
        "(turning a correlation, association, or observation into a strong direct causal claim like "
        "'directly causes' or 'proves that X drives Y', or turning a causal claim into 'is merely "
        "coincidentally associated with without causal effect') while keeping the same technical terms."
    ),
    "qualifier_conflict": (
        "Rewrite the sentence as a Conclusion-section claim that introduces a clear QUALIFIER CONFLICT "
        "(changing the strength, certainty, or frequency qualifier in an incompatible way, e.g., "
        "'modest/partial/occasionally/may' vs 'complete/always/eliminates/consistently') while keeping "
        "the same domain nouns and technical terms."
    ),
    "direct_contradiction": (
        "Rewrite the sentence as a Conclusion-section claim that DIRECTLY CONTRADICTS its empirical "
        "direction or outcome (e.g. 'improves' -> 'degrades', 'increases' -> 'decreases', 'outperforms' "
        "-> 'underperforms') while keeping the same technical subject and phrasing structure."
    ),
    "entailed_paraphrase": (
        "Rewrite the sentence as a faithful, semantically equivalent PARAPHRASE for another section "
        "of the same paper. Preserve the exact scope, causality, qualifiers, and factual meaning so "
        "both sentences mutually entail each other, using slightly different phrasing."
    ),
}


def _extract_rewritten_sentence(raw: str) -> str | None:
    cleaned = _THINK_RE.sub("", raw).strip()
    m = _FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and isinstance(obj.get("rewritten"), str):
            text = " ".join(obj["rewritten"].split()).strip()
            return text if len(text) >= 25 else None
    except Exception:
        pass
    # Fallback: single non-empty line without quotes
    lines = [ln.strip().strip('"') for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        text = " ".join(lines[0].split()).strip()
        return text if len(text) >= 25 else None
    return None


def cmd_generate(args: argparse.Namespace) -> int:
    model = args.model or os.environ.get("GQ_MODEL", "").strip()
    if not model:
        raise SystemExit("ERROR: --model or $GQ_MODEL is required for generate stage")
    docs = _load_arxiv_docs(Path(args.sections_jsonl), max_docs=args.clean_docs)
    target_classes: list[str] = []
    for _ in range(args.per_subtype):
        target_classes.extend(PERTURBATION_SUBTYPES)
    target_classes.extend(["entailed_paraphrase"] * args.entailed_count)

    total_needed = len(target_classes)
    seeds = _extract_seed_claims(docs, total_needed)
    if len(seeds) < total_needed:
        raise SystemExit(f"ERROR: only found {len(seeds)} claim seeds, needed {total_needed}")

    client = LocalGatewayClient(
        base_url=args.gateway_url,
        model=model,
        timeout_s=90.0,
    )

    def _gen_one(idx: int, seed: dict[str, Any], target_class: str) -> dict[str, Any] | None:
        instr = _GENERATION_INSTRUCTIONS[target_class]
        prompt = (
            f"{instr}\n"
            'Return ONLY a JSON object with a single key "rewritten" containing one sentence.\n'
            f"Original sentence ({seed['section_heading']}): {seed['text']}"
        )
        rewritten: str | None = None
        for _attempt in range(2):
            try:
                raw = client.complete(prompt)
                rewritten = _extract_rewritten_sentence(raw)
                if rewritten and rewritten.lower() != seed["text"].lower():
                    break
            except Exception as exc:
                print(f"[generate] warning idx={idx} err={exc}", file=sys.stderr)
        if not rewritten:
            print(f"[generate] skipped idx={idx} ({target_class})", file=sys.stderr)
            return None
        other_heading = "Conclusion" if seed["section_heading"].lower() != "conclusion" else "Discussion"
        return {
            "pair_id": f"bench_{idx:03d}_{target_class}",
            "doc_id": seed["doc_id"],
            "domain": seed["domain"],
            "ground_truth_class": target_class,
            "is_conflict": target_class in PERTURBATION_SUBTYPES,
            "section_a_id": seed["section_id"],
            "section_a_heading": seed["section_heading"],
            "text_a": seed["text"],
            "section_b_id": "sec_synth_b",
            "section_b_heading": other_heading,
            "text_b": rewritten,
        }

    results_by_idx: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(_gen_one, idx, seed, cls): idx
            for idx, (seed, cls) in enumerate(zip(seeds, target_classes))
        }
        done_count = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            rec = fut.result()
            if rec is not None:
                results_by_idx[idx] = rec
            done_count += 1
            if done_count % 16 == 0 or done_count == total_needed:
                print(
                    f"[generate] {done_count}/{total_needed} done ({len(results_by_idx)} valid) "
                    f"in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    labeled_pairs = [results_by_idx[i] for i in sorted(results_by_idx)]

    # Extract clean-doc claim sentences (up to 30 claim sentences per doc across sections)
    clean_docs_payload: list[dict[str, Any]] = []
    for doc in docs:
        units: list[dict[str, Any]] = []
        for sec in doc["sections"]:
            sec_claims = [s for s in sec["sentences"] if _CLAIM_CUE_RE.search(s)]
            for s_idx, st in enumerate(sec_claims[:10]):
                units.append(
                    {
                        "node_id": f"{doc['doc_id']}::{sec['section_id']}::s{s_idx}",
                        "section_id": sec["section_id"],
                        "section_heading": sec["heading"],
                        "text": st,
                    }
                )
        clean_docs_payload.append(
            {
                "doc_id": doc["doc_id"],
                "domain": doc["domain"],
                "units": units,
            }
        )

    out_path = Path(args.work_dir) / "stage1_generated.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator_model": model,
        "generator_family": _model_family(model),
        "sections_jsonl": str(args.sections_jsonl),
        "labeled_pairs": labeled_pairs,
        "clean_docs": clean_docs_payload,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[generate] wrote {len(labeled_pairs)} labeled pairs and {len(clean_docs_payload)} clean docs to {out_path}")
    return 0


def cmd_score_fast(args: argparse.Namespace) -> int:
    from service.live_analysis_server import load_local_nli_scorer, make_bge_m3_embedder

    in_path = Path(args.work_dir) / "stage1_generated.json"
    stage1 = json.loads(in_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    embed_fn = make_bge_m3_embedder(device=args.device, batch_size=32, local_files_only=True)
    nli_fn, nli_stats = load_local_nli_scorer(batch_size=32)
    print(
        f"[score-fast] loaded BGE-M3 ({getattr(embed_fn, 'load_s', 0)}s) + "
        f"DeBERTa-NLI ({nli_stats.get('load_s', 0)}s) on {nli_stats.get('device')}",
        flush=True,
    )

    # 1. Embed & NLI-score labeled pairs
    labeled_pairs = stage1["labeled_pairs"]
    pair_nodes: list[DirtyNode] = []
    for p in labeled_pairs:
        pair_nodes.append(DirtyNode(node_id=f"{p['pair_id']}::a", text=p["text_a"], level="sentence"))
        pair_nodes.append(DirtyNode(node_id=f"{p['pair_id']}::b", text=p["text_b"], level="sentence"))
    pair_vecs = embed_fn(tuple(pair_nodes))

    nli_inputs: list[tuple[str, str]] = []
    for p in labeled_pairs:
        nli_inputs.append((p["text_a"], p["text_b"]))
        nli_inputs.append((p["text_b"], p["text_a"]))
    nli_outs = nli_fn.score_batch(nli_inputs)

    scored_labeled: list[dict[str, Any]] = []
    for idx, p in enumerate(labeled_pairs):
        va = pair_vecs[2 * idx]
        vb = pair_vecs[2 * idx + 1]
        sim = _cosine_sim(va, vb)
        res_ab = nli_outs[2 * idx]
        res_ba = nli_outs[2 * idx + 1]
        nli_contra = max(float(res_ab.contradiction_prob), float(res_ba.contradiction_prob))
        nli_entail = min(float(res_ab.entailment_prob), float(res_ba.entailment_prob))
        nli_neutral = max(float(res_ab.neutral_prob), float(res_ba.neutral_prob))

        cand = CascadeCandidate(
            unit_a=CascadeUnit(
                node_id=f"{p['pair_id']}::a",
                section_id=p["section_a_id"],
                section_heading=p["section_a_heading"],
                text=p["text_a"],
                role="report_finding_or_observation",
            ),
            unit_b=CascadeUnit(
                node_id=f"{p['pair_id']}::b",
                section_id=p["section_b_id"],
                section_heading=p["section_b_heading"],
                text=p["text_b"],
                role="states_own_conclusion",
                states_own_conclusion=True,
            ),
            similarity=sim,
            nli_contradiction=nli_contra,
            nli_entailment=nli_entail,
            nli_neutral=nli_neutral,
            pair_id=p["pair_id"],
        )
        selected = select_cascade_candidates([cand], max_pairs_per_doc=1)
        scored_labeled.append(
            {
                **p,
                "similarity": round(sim, 6),
                "nli_contradiction": round(nli_contra, 6),
                "nli_entailment": round(nli_entail, 6),
                "nli_neutral": round(nli_neutral, 6),
                "fast_nli_detected": nli_contra >= DEFAULT_AUTO_CONTRADICTION_THRESHOLD,
                "cascade_selected": len(selected) == 1,
            }
        )

    # 2. Embed & NLI-score clean public arXiv docs
    scored_clean_docs: list[dict[str, Any]] = []
    for doc in stage1["clean_docs"]:
        units = doc["units"]
        if len(units) < 2:
            scored_clean_docs.append(
                {
                    "doc_id": doc["doc_id"],
                    "domain": doc["domain"],
                    "n_units": len(units),
                    "n_cross_section_pairs": 0,
                    "n_sim_ge_070": 0,
                    "fast_nli_flagged": [],
                    "cascade_selected": [],
                }
            )
            continue
        dnodes = tuple(DirtyNode(node_id=u["node_id"], text=u["text"], level="sentence") for u in units)
        dvecs = embed_fn(dnodes)

        total_cross = 0
        high_sim_pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        for i in range(len(units)):
            for j in range(i + 1, len(units)):
                if units[i]["section_id"] == units[j]["section_id"]:
                    continue
                total_cross += 1
                sim = _cosine_sim(dvecs[i], dvecs[j])
                if sim >= DEFAULT_MIN_SIMILARITY:
                    high_sim_pairs.append((units[i], units[j], sim))

        high_sim_pairs.sort(key=lambda x: -x[2])
        high_sim_pairs = high_sim_pairs[:40]  # bounded per doc

        fast_flagged: list[dict[str, Any]] = []
        raw_cands: list[CascadeCandidate] = []
        cand_meta: dict[str, dict[str, Any]] = {}
        if high_sim_pairs:
            doc_nli_in: list[tuple[str, str]] = []
            for ua, ub, _sim in high_sim_pairs:
                doc_nli_in.append((ua["text"], ub["text"]))
                doc_nli_in.append((ub["text"], ua["text"]))
            doc_nli_out = nli_fn.score_batch(doc_nli_in)
            for idx, (ua, ub, sim) in enumerate(high_sim_pairs):
                res_ab = doc_nli_out[2 * idx]
                res_ba = doc_nli_out[2 * idx + 1]
                nli_contra = max(float(res_ab.contradiction_prob), float(res_ba.contradiction_prob))
                nli_entail = min(float(res_ab.entailment_prob), float(res_ba.entailment_prob))
                nli_neutral = max(float(res_ab.neutral_prob), float(res_ba.neutral_prob))
                pid = "::".join(sorted((ua["node_id"], ub["node_id"])))
                rec = {
                    "pair_id": pid,
                    "doc_id": doc["doc_id"],
                    "section_a_id": ua["section_id"],
                    "section_a_heading": ua["section_heading"],
                    "node_a_id": ua["node_id"],
                    "text_a": ua["text"],
                    "section_b_id": ub["section_id"],
                    "section_b_heading": ub["section_heading"],
                    "node_b_id": ub["node_id"],
                    "text_b": ub["text"],
                    "similarity": round(sim, 6),
                    "nli_contradiction": round(nli_contra, 6),
                    "nli_entailment": round(nli_entail, 6),
                    "nli_neutral": round(nli_neutral, 6),
                }
                if nli_contra >= DEFAULT_AUTO_CONTRADICTION_THRESHOLD:
                    fast_flagged.append(rec)
                else:
                    raw_cands.append(
                        CascadeCandidate(
                            unit_a=CascadeUnit(
                                node_id=ua["node_id"],
                                section_id=ua["section_id"],
                                section_heading=ua["section_heading"],
                                text=ua["text"],
                                role="report_finding_or_observation",
                            ),
                            unit_b=CascadeUnit(
                                node_id=ub["node_id"],
                                section_id=ub["section_id"],
                                section_heading=ub["section_heading"],
                                text=ub["text"],
                                role="report_finding_or_observation",
                            ),
                            similarity=sim,
                            nli_contradiction=nli_contra,
                            nli_entailment=nli_entail,
                            nli_neutral=nli_neutral,
                            pair_id=pid,
                        )
                    )
                    cand_meta[pid] = rec

        selected_cands = select_cascade_candidates(raw_cands, max_pairs_per_doc=DEFAULT_MAX_PAIRS_PER_DOC)
        scored_clean_docs.append(
            {
                "doc_id": doc["doc_id"],
                "domain": doc["domain"],
                "n_units": len(units),
                "n_cross_section_pairs": total_cross,
                "n_sim_ge_070": len(high_sim_pairs),
                "fast_nli_flagged": fast_flagged,
                "cascade_selected": [cand_meta[c.pair_id] for c in selected_cands],
            }
        )

    out_path = Path(args.work_dir) / "stage2_fast_scored.json"
    out_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator_model": stage1["generator_model"],
        "generator_family": stage1["generator_family"],
        "fast_device": nli_stats.get("device"),
        "bge_m3_device": getattr(embed_fn, "device_name", args.device),
        "nli_calls": nli_stats.get("calls", 0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scored_labeled": scored_labeled,
        "scored_clean_docs": scored_clean_docs,
    }
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_esc_labeled = sum(1 for r in scored_labeled if r["cascade_selected"])
    n_fast_labeled = sum(1 for r in scored_labeled if r["fast_nli_detected"])
    n_esc_clean = sum(len(d["cascade_selected"]) for d in scored_clean_docs)
    n_fast_clean = sum(len(d["fast_nli_flagged"]) for d in scored_clean_docs)
    print(
        f"[score-fast] done in {out_payload['elapsed_s']}s: "
        f"labeled fast={n_fast_labeled} escalated={n_esc_labeled}/{len(scored_labeled)}; "
        f"clean({len(scored_clean_docs)} docs) fast={n_fast_clean} escalated={n_esc_clean}",
        flush=True,
    )
    return 0


def _to_candidate(rec: dict[str, Any]) -> CascadeCandidate:
    return CascadeCandidate(
        unit_a=CascadeUnit(
            node_id=rec.get("node_a_id") or f"{rec['pair_id']}::a",
            section_id=rec["section_a_id"],
            section_heading=rec["section_a_heading"],
            text=rec["text_a"],
            role="report_finding_or_observation",
        ),
        unit_b=CascadeUnit(
            node_id=rec.get("node_b_id") or f"{rec['pair_id']}::b",
            section_id=rec["section_b_id"],
            section_heading=rec["section_b_heading"],
            text=rec["text_b"],
            role="states_own_conclusion",
            states_own_conclusion=True,
        ),
        similarity=float(rec["similarity"]),
        nli_contradiction=float(rec["nli_contradiction"]),
        nli_entailment=float(rec["nli_entailment"]),
        nli_neutral=float(rec["nli_neutral"]),
        pair_id=rec["pair_id"],
    )


def cmd_verify_cascade(args: argparse.Namespace) -> int:
    verifier_model = args.model or os.environ.get("GQ_MODEL", "").strip()
    if not verifier_model:
        raise SystemExit("ERROR: --model or $GQ_MODEL is required for verify-cascade stage")

    in_path = Path(args.work_dir) / "stage2_fast_scored.json"
    stage2 = json.loads(in_path.read_text(encoding="utf-8"))

    gen_model = str(stage2["generator_model"])
    gen_fam = str(stage2["generator_family"])
    ver_fam = _model_family(verifier_model)
    cross_family_verified = gen_fam != ver_fam
    if not cross_family_verified:
        raise SystemExit(
            f"ERROR: generator ({gen_model} / {gen_fam}) and verifier ({verifier_model} / {ver_fam}) "
            "must be strictly cross-family!"
        )

    client = LocalGatewayClient(
        base_url=args.gateway_url,
        model=verifier_model,
        timeout_s=300.0,
    )

    # Warm up model load inside the lease so cold-load (~176s for qwen3.8-27b-hq)
    # never causes per-pair timeouts during run_consistency_cascade.
    try:
        client.complete('Return {"status": "ok"}.')
    except Exception as exc:
        print(f"[verify-cascade] warmup note: {exc}", file=sys.stderr, flush=True)

    t0 = time.perf_counter()
    # 1. Verify escalated labeled pairs via production run_consistency_cascade
    escalated_labeled_recs = [r for r in stage2["scored_labeled"] if r["cascade_selected"]]
    labeled_cands = [_to_candidate(r) for r in escalated_labeled_recs]
    labeled_signals = run_consistency_cascade(
        labeled_cands,
        verifier_fn=client,
        verifier_model=verifier_model,
        max_workers=4,
        timeout_s=1800.0,
        pre_filtered=True,
    )
    cascade_by_pair: dict[str, dict[str, Any]] = {}
    for sig in labeled_signals:
        pid = sig["value"]["evidence"]["pair_id"]
        if pid not in cascade_by_pair:
            cascade_by_pair[pid] = sig

    # 2. Verify escalated clean-doc pairs via production run_consistency_cascade
    clean_cascade_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_clean_cands: list[tuple[str, CascadeCandidate]] = []
    for doc in stage2["scored_clean_docs"]:
        for rec in doc["cascade_selected"]:
            all_clean_cands.append((doc["doc_id"], _to_candidate(rec)))

    if all_clean_cands:
        clean_signals = run_consistency_cascade(
            [c for _, c in all_clean_cands],
            verifier_fn=client,
            verifier_model=verifier_model,
            max_workers=4,
            timeout_s=1800.0,
            pre_filtered=True,
        )
        pair_to_doc = {c.pair_id: did for did, c in all_clean_cands}
        seen_clean_pids: set[str] = set()
        for sig in clean_signals:
            pid = sig["value"]["evidence"]["pair_id"]
            if pid in seen_clean_pids:
                continue
            seen_clean_pids.add(pid)
            clean_cascade_by_doc[pair_to_doc[pid]].append(sig)

    elapsed_s = round(time.perf_counter() - t0, 2)

    # 3. Compute honest metrics & per-subtype funnel
    per_subtype_counts: dict[str, dict[str, int]] = {
        st: {"total": 0, "fast_detected": 0, "cascade_detected": 0, "combined_detected": 0}
        for st in PERTURBATION_SUBTYPES
    }
    per_subtype_funnel: dict[str, dict[str, int]] = {
        st: {
            "total": 0,
            "fast_detected": 0,
            "filtered_out_before_cascade": 0,
            "escalated_to_cascade": 0,
            "cascade_detected": 0,
            "combined_detected": 0,
        }
        for st in PERTURBATION_SUBTYPES
    }
    entailed_total = 0
    entailed_fast_fp = 0
    entailed_cascade_fp = 0
    entailed_combined_fp = 0

    for rec in stage2["scored_labeled"]:
        gt = rec["ground_truth_class"]
        fast_hit = bool(rec["fast_nli_detected"])
        escalated = bool(rec["cascade_selected"])
        filtered_out = (not fast_hit) and (not escalated)
        casc_hit = rec["pair_id"] in cascade_by_pair
        combined_hit = fast_hit or casc_hit
        if gt in PERTURBATION_SUBTYPES:
            per_subtype_counts[gt]["total"] += 1
            per_subtype_funnel[gt]["total"] += 1
            if fast_hit:
                per_subtype_counts[gt]["fast_detected"] += 1
                per_subtype_funnel[gt]["fast_detected"] += 1
            if filtered_out:
                per_subtype_funnel[gt]["filtered_out_before_cascade"] += 1
            if escalated:
                per_subtype_funnel[gt]["escalated_to_cascade"] += 1
            if casc_hit:
                per_subtype_counts[gt]["cascade_detected"] += 1
                per_subtype_funnel[gt]["cascade_detected"] += 1
            if combined_hit:
                per_subtype_counts[gt]["combined_detected"] += 1
                per_subtype_funnel[gt]["combined_detected"] += 1
        elif gt == "entailed_paraphrase":
            entailed_total += 1
            if fast_hit:
                entailed_fast_fp += 1
            if casc_hit:
                entailed_cascade_fp += 1
            if combined_hit:
                entailed_combined_fp += 1

    total_conflicts = sum(v["total"] for v in per_subtype_counts.values())
    total_combined_detected = sum(v["combined_detected"] for v in per_subtype_counts.values())
    total_fast_detected = sum(v["fast_detected"] for v in per_subtype_counts.values())
    total_cascade_detected = sum(v["cascade_detected"] for v in per_subtype_counts.values())

    contradiction_recall = (
        round(total_combined_detected / total_conflicts, 4) if total_conflicts else 0.0
    )
    fast_only_recall = round(total_fast_detected / total_conflicts, 4) if total_conflicts else 0.0
    per_subtype_recall = {
        st: round(v["combined_detected"] / v["total"], 4) if v["total"] else 0.0
        for st, v in per_subtype_counts.items()
    }
    entailed_paraphrase_fp_rate = (
        round(entailed_combined_fp / entailed_total, 4) if entailed_total else 0.0
    )

    n_clean_docs = len(stage2["scored_clean_docs"])
    total_clean_cross = sum(d["n_cross_section_pairs"] for d in stage2["scored_clean_docs"])
    total_clean_escalated = sum(len(d["cascade_selected"]) for d in stage2["scored_clean_docs"])
    total_clean_fast_flagged = sum(len(d["fast_nli_flagged"]) for d in stage2["scored_clean_docs"])
    total_clean_cascade_flagged = sum(len(v) for v in clean_cascade_by_doc.values())
    total_clean_flagged = total_clean_fast_flagged + total_clean_cascade_flagged
    clean_doc_pairs_per_doc = (
        round(total_clean_flagged / n_clean_docs, 4) if n_clean_docs else 0.0
    )

    escalation_rate_labeled = (
        round(len(escalated_labeled_recs) / len(stage2["scored_labeled"]), 4)
        if stage2["scored_labeled"]
        else 0.0
    )
    escalation_rate_clean = (
        round(total_clean_escalated / total_clean_cross, 4) if total_clean_cross else 0.0
    )

    all_targets_met = (
        contradiction_recall >= 0.90
        and entailed_paraphrase_fp_rate <= 0.05
        and clean_doc_pairs_per_doc <= 1.0
    )

    gq_leases = json.loads(args.gq_leases_json) if args.gq_leases_json else {}
    unload_outcomes = json.loads(args.unload_outcomes_json) if args.unload_outcomes_json else {}

    bench_result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "basis": "LLM-built / cross-family public arXiv 4-perturbation benchmark (provisional)",
        "expert_count": 0,
        "cost_usd": 0.0,
        "generator_model": gen_model,
        "generator_family": gen_fam,
        "verifier_model": verifier_model,
        "verifier_family": ver_fam,
        "cross_family_verified": cross_family_verified,
        "fast_stack": {
            "embedder": "BAAI/bge-m3",
            "nli_model": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
            "device": stage2.get("bge_m3_device"),
        },
        "dataset": {
            "source": "public-ood-eval/sections.jsonl (source=arxiv only; zero private text)",
            "clean_docs_count": n_clean_docs,
            "perturbed_pairs_count": total_conflicts,
            "entailed_paraphrase_pairs_count": entailed_total,
        },
        "contradiction_recall": contradiction_recall,
        "fast_only_contradiction_recall": fast_only_recall,
        "per_subtype_recall": per_subtype_recall,
        "per_subtype_counts": per_subtype_counts,
        "per_subtype_funnel": per_subtype_funnel,
        "entailed_paraphrase_fp_rate": entailed_paraphrase_fp_rate,
        "entailed_paraphrase_fp_counts": {
            "total": entailed_total,
            "fast_nli_fp": entailed_fast_fp,
            "cascade_fp": entailed_cascade_fp,
            "combined_fp": entailed_combined_fp,
        },
        "clean_doc_pairs_per_doc": clean_doc_pairs_per_doc,
        "clean_doc_counts": {
            "docs": n_clean_docs,
            "cross_section_pairs": total_clean_cross,
            "escalated_pairs": total_clean_escalated,
            "fast_nli_flagged": total_clean_fast_flagged,
            "cascade_flagged": total_clean_cascade_flagged,
            "total_flagged": total_clean_flagged,
        },
        "escalation_rate": escalation_rate_clean,
        "escalation_rate_labeled": escalation_rate_labeled,
        "targets": {
            "contradiction_recall_min": 0.90,
            "entailed_paraphrase_fp_rate_max": 0.05,
            "clean_doc_pairs_per_doc_max": 1.0,
        },
        "all_targets_met": all_targets_met,
        "verify_elapsed_s": elapsed_s,
        "gq_leases": gq_leases,
        "unload_outcomes": unload_outcomes,
    }

    results_out = Path(args.results_out)
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(
        json.dumps(bench_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 4. Build 15-pair D-199 side-by-side operator touchpoint JSON (public arXiv only)
    touchpoint_pairs: list[dict[str, Any]] = []
    # Pick 3 from each of the 4 conflict subtypes (preferring cascade-detected, then fast-detected)
    # + 3 from entailed_paraphrase = 15 pairs total.
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in stage2["scored_labeled"]:
        by_class[rec["ground_truth_class"]].append(rec)

    for cls in ALL_PAIR_CLASSES:
        items = by_class.get(cls, [])
        # Sort so cascade-detected come first for conflict classes
        items_sorted = sorted(
            items,
            key=lambda r: (
                0 if r["pair_id"] in cascade_by_pair else (1 if r["fast_nli_detected"] else 2),
                -float(r["similarity"]),
            ),
        )
        for rec in items_sorted[:3]:
            sig = cascade_by_pair.get(rec["pair_id"])
            if sig is not None:
                detected_by = "slow_cascade"
                conflict_subtype = sig["value"]["evidence"]["conflict_subtype"]
                cascade_obs = sig["value"]["observation"]
                cascade_conf = sig["confidence"]
            elif rec["fast_nli_detected"]:
                detected_by = "fast_nli"
                conflict_subtype = "direct_contradiction"
                cascade_obs = "Fast-layer NLI exceeded contradiction threshold (>= 0.75)."
                cascade_conf = rec["nli_contradiction"]
            else:
                detected_by = "silent"
                conflict_subtype = "none"
                cascade_obs = "No conflict emitted."
                cascade_conf = 0.0

            touchpoint_pairs.append(
                {
                    "pair_id": rec["pair_id"],
                    "doc_id": rec["doc_id"],
                    "domain": rec["domain"],
                    "ground_truth_class": rec["ground_truth_class"],
                    "detected_by": detected_by,
                    "conflict_subtype": conflict_subtype,
                    "anchor_a": {
                        "section_id": rec["section_a_id"],
                        "section_heading": rec["section_a_heading"],
                        "sentence_text": rec["text_a"],
                    },
                    "anchor_b": {
                        "section_id": rec["section_b_id"],
                        "section_heading": rec["section_b_heading"],
                        "sentence_text": rec["text_b"],
                    },
                    "fast_scores": {
                        "bge_m3_similarity": rec["similarity"],
                        "nli_contradiction": rec["nli_contradiction"],
                        "nli_entailment": rec["nli_entailment"],
                        "nli_neutral": rec["nli_neutral"],
                    },
                    "cascade_observation": cascade_obs,
                    "cascade_confidence": cascade_conf,
                    "verifier_model": verifier_model,
                }
            )

    touchpoint_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "basis": "LLM-built / public arXiv D-199 touchpoint for operator judgment (provisional)",
        "expert_count": 0,
        "source": "public-ood-eval/sections.jsonl (source=arxiv only; zero private corpus text)",
        "generator_model": gen_model,
        "verifier_model": verifier_model,
        "cross_family_verified": cross_family_verified,
        "pair_count": len(touchpoint_pairs),
        "pairs": touchpoint_pairs,
    }
    touchpoint_out = Path(args.touchpoint_out)
    touchpoint_out.parent.mkdir(parents=True, exist_ok=True)
    touchpoint_out.write_text(
        json.dumps(touchpoint_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"[verify-cascade] done in {elapsed_s}s: recall={contradiction_recall} "
        f"per_subtype={per_subtype_recall} entailed_fp={entailed_paraphrase_fp_rate} "
        f"clean_pairs_per_doc={clean_doc_pairs_per_doc} all_targets_met={all_targets_met}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--sections-jsonl", default=str(DEFAULT_SECTIONS_JSONL))
    p_gen.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p_gen.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    p_gen.add_argument("--model", default="")
    p_gen.add_argument("--clean-docs", type=int, default=15)
    p_gen.add_argument("--per-subtype", type=int, default=12)
    p_gen.add_argument("--entailed-count", type=int, default=48)

    p_fast = sub.add_parser("score-fast")
    p_fast.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p_fast.add_argument("--device", choices=("cuda", "cpu"), default="cuda")

    p_ver = sub.add_parser("verify-cascade")
    p_ver.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p_ver.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    p_ver.add_argument("--model", default="")
    p_ver.add_argument("--results-out", default=str(DEFAULT_RESULTS_JSON))
    p_ver.add_argument("--touchpoint-out", default=str(DEFAULT_TOUCHPOINT_JSON))
    p_ver.add_argument("--gq-leases-json", default="")
    p_ver.add_argument("--unload-outcomes-json", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "score-fast":
        return cmd_score_fast(args)
    if args.cmd == "verify-cascade":
        return cmd_verify_cascade(args)
    raise ValueError(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
