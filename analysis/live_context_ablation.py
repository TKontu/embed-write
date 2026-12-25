"""PT-03 live context-features ablation runner on real BGE-M3 embeddings (pure stdlib).

Builds a PT-03 context map from public open-license section JSONL and ``documents.jsonl``,
then evaluates 4 feature arms (``baseline``, ``section_only``, ``neighbours_only``, ``both``)
for both ``logreg`` and ``mlp`` on the exact PT-01 document split (``seed=0``,
``held_out_fraction=0.2``) using ``analysis.context_features`` and ``analysis.classifier_head``.

Invariants upheld:
- D-170: strictly ``"llm_built"`` provisional provenance (``expert_count = 0``).
- I2: sentence-level embeddings only (neighbours are other sentence vectors, never
  paragraph or section vectors).
- I6: no signal flag or gate is changed or enabled.
- I8: no aggregate quality/coherence score in any output payload.
- I9: strictly offline; pure stdlib (no ``torch`` import).

Connections / scale:
- CLI entrypoint (``python3 -m analysis.live_context_ablation``); unwired in the editor shell
  by design until PT-05 / the fast layer consumes the PT-03 keep/drop verdict.
- Streams JSONL inputs during context construction without retaining raw sentence text;
  ablation holds split vectors and augmented vectors in memory (100k-sentence bound untested).
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

from analysis.classifier_head import evaluate, load_vectors, make_model
from analysis.context_features import augment, load_context, section_vocab
from analysis.label_store import CandidateLabelStore
from analysis.live_distill import (
    DEFAULT_OUT_DIR as DEFAULT_DISTILL_DIR,
    DEFAULT_PUBLIC_JSONL,
    FORBIDDEN_PATH_TOKENS,
    FORBIDDEN_SOURCE_VALUES,
    FORBIDDEN_USE_VALUES,
    _sha256_file,
    _thread_caps_env,
    _utc_now_iso,
    _write_json_atomic,
    _write_jsonl_atomic,
    segment_sentences_deterministic,
    validate_public_input_path,
    validate_safe_out_dir,
)
from analysis.training_set import build_training_set, load_document_map

DEFAULT_PT03_OUT_DIR = Path("/work/embed-write/output/pt03-r313")

CANONICAL_SECTION_TYPES: tuple[str, ...] = (
    "abstract",
    "introduction",
    "related_work",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "other",
)

ARM_SPECS: tuple[tuple[str, bool, bool], ...] = (
    ("baseline", False, False),
    ("section_only", False, True),
    ("neighbours_only", True, False),
    ("both", True, True),
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Ordered rules for deterministic canonical section-type bucketing.
_OTHER_BACKMATTER_RE = re.compile(
    r"\b("
    r"acknowledg(?:e)?ments?|availability|disclosure|ethic(?:s|al)|appendix|references?"
    r")\b"
)
_GUTENBERG_STRUCTURAL_RE = re.compile(
    r"^(?:chapter|part|section\s+\d+|of\s+francis)\b"
)
_SECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abstract", re.compile(r"\babstract\b")),
    (
        "conclusion",
        re.compile(r"\b(?:conclusions?|concluding|future\s+work)\b"),
    ),
    (
        "discussion",
        re.compile(r"\b(?:discussion|limitations?)\b"),
    ),
    (
        "related_work",
        re.compile(
            r"\b(?:related\s+works?|background|literature|prior\s+work|preliminaries)\b"
        ),
    ),
    (
        "introduction",
        re.compile(
            r"\b(?:introduction|overview|motivation|problem\s+(?:statement|formulation))\b"
        ),
    ),
    (
        "results",
        re.compile(
            r"\b(?:results?|evaluation|experiments?|benchmarks?|empirical|"
            r"simulations?|performance|numerical|qualitative\s+analysis|"
            r"real\s+data|case\s+study|application|baselines?)\b"
        ),
    ),
    (
        "methods",
        re.compile(
            r"\b(?:methods?|methodology|models?|modeling|algorithms?|framework|"
            r"architecture|datasets?|data|estimation|inference|theory|theoretical|"
            r"formulation|approach|implementation)\b"
        ),
    ),
)

# Shared read-only state for fork-based worker processes (Linux CoW).
_FORK_STATE: dict[str, Any] = {}


def normalize_section_type(heading: str | None) -> str:
    """Deterministically map a raw section heading into a canonical PT-03 section_type."""
    if not isinstance(heading, str):
        return "other"
    norm = _NON_ALNUM_RE.sub(" ", heading.lower()).strip()
    if not norm:
        return "other"
    if _OTHER_BACKMATTER_RE.search(norm):
        return "other"
    if _GUTENBERG_STRUCTURAL_RE.match(norm):
        return "other"
    for canonical, pattern in _SECTION_RULES:
        if pattern.search(norm):
            return canonical
    return "other"


def _iter_public_node_metadata(
    public_jsonl: Path,
) -> dict[str, tuple[str, str, str]]:
    """Stream public.jsonl and return {node_id: (doc_id, section_id, section_type)}.

    Retains zero raw sentence text in memory and enforces strict public-only metadata guards.
    """
    node_meta: dict[str, tuple[str, str, str]] = {}
    with public_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: invalid JSON: {exc}"
                ) from None
            if not isinstance(row, dict):
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: expected JSON object"
                )

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: missing or empty 'doc' metadata"
                )
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{public_jsonl}: line {lineno}: forbidden private marker "
                        f"{tok!r} in doc metadata"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: missing or empty 'use' metadata"
                )
            if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: forbidden 'use' metadata value {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: forbidden 'source' metadata value {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            section_type = normalize_section_type(row.get("heading"))
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: 'paragraphs' must be a list"
                )

            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{public_jsonl}: line {lineno}: paragraph {p_idx} must be a JSON object"
                    )
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    n_sents = sum(1 for s in raw_frame if s.strip())
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        raise ValueError(
                            f"{public_jsonl}: line {lineno}: paragraph {p_idx} 'text' must be str"
                        )
                    n_sents = len(segment_sentences_deterministic(raw_text))

                for s_idx in range(n_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in node_meta:
                        node_id = f"{node_id}__r{lineno}"
                    node_meta[node_id] = (doc_id, section_id, section_type)

    if not node_meta:
        raise ValueError(f"{public_jsonl}: no sentences found")
    return node_meta


def build_context_jsonl(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    documents_jsonl: Path | str = DEFAULT_DISTILL_DIR / "documents.jsonl",
    out_path: Path | str = DEFAULT_PT03_OUT_DIR / "context.jsonl",
) -> dict[str, Any]:
    """Stream public.jsonl and documents.jsonl to emit exact PT-03 context.jsonl."""
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_docs = validate_public_input_path(documents_jsonl)
    resolved_out = validate_safe_out_dir(out_path)

    node_meta = _iter_public_node_metadata(resolved_public)

    records: list[dict[str, Any]] = []
    sec_counters: Counter[tuple[str, str]] = Counter()
    docs_seen: set[str] = set()
    sections_seen: set[tuple[str, str]] = set()
    type_counts: Counter[str] = Counter()

    with resolved_docs.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{resolved_docs}: line {lineno}: invalid JSON: {exc}"
                ) from None
            if (
                not isinstance(rec, dict)
                or not isinstance(rec.get("node_id"), str)
                or not isinstance(rec.get("document_id"), str)
            ):
                raise ValueError(
                    f"{resolved_docs}: line {lineno}: expected object with str node_id/document_id"
                )
            node_id = rec["node_id"]
            doc_id = rec["document_id"]
            meta = node_meta.get(node_id)
            if meta is None:
                raise ValueError(
                    f"{resolved_docs}: line {lineno}: node_id {node_id!r} not found in {resolved_public}"
                )
            meta_doc, section_id, section_type = meta
            if meta_doc != doc_id:
                raise ValueError(
                    f"{resolved_docs}: line {lineno}: document_id mismatch for {node_id!r}: "
                    f"{doc_id!r} != {meta_doc!r}"
                )

            sec_key = (doc_id, section_id)
            idx = sec_counters[sec_key]
            sec_counters[sec_key] = idx + 1
            docs_seen.add(doc_id)
            sections_seen.add(sec_key)
            type_counts[section_type] += 1

            records.append(
                {
                    "node_id": node_id,
                    "document_id": doc_id,
                    "section_id": section_id,
                    "section_type": section_type,
                    "index": idx,
                }
            )

    if not records:
        raise ValueError(f"{resolved_docs}: no document records found")

    _write_jsonl_atomic(resolved_out, records)
    return {
        "records": len(records),
        "documents": len(docs_seen),
        "sections": len(sections_seen),
        "section_type_counts": dict(sorted(type_counts.items())),
        "path": str(resolved_out),
        "sha256": _sha256_file(resolved_out),
        "bytes": resolved_out.stat().st_size,
    }


def _run_single_arm(
    model_name: str,
    arm_name: str,
    use_neighbours: bool,
    use_section: bool,
    *,
    train_rows: Sequence[tuple[str, str, str, str]],
    held_out_rows: Sequence[tuple[str, str, str, str]],
    vectors: Mapping[str, Sequence[float]],
    context: Mapping[str, Mapping[str, Any]],
    vocab: Sequence[str],
    seed: int,
    model_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Train and evaluate one (model, arm) pair; pure-Python deterministic."""
    t0 = time.perf_counter()
    used_vocab = list(vocab) if use_section else []
    if not use_neighbours and not use_section:
        feats = vectors
    else:
        feats = augment(
            vectors,
            context,
            use_neighbours=use_neighbours,
            use_section=use_section,
            vocab=used_vocab,
        )

    head = make_model(model_name, seed=seed, **model_kwargs).fit(train_rows, feats)
    ev = evaluate(head, held_out_rows, feats)
    wall_s = round(time.perf_counter() - t0, 4)

    per_move = {
        label: {
            "f1": round(float(metrics["f1"]), 6),
            "precision": round(float(metrics["precision"]), 6),
            "recall": round(float(metrics["recall"]), 6),
            "support": int(metrics["support"]),
            "seen_in_train": bool(metrics["seen_in_train"]),
        }
        for label, metrics in sorted(ev["per_label"].items())
    }
    return {
        "model": model_name,
        "arm": arm_name,
        "use_neighbours": use_neighbours,
        "use_section": use_section,
        "feature_dim": int(head.dim),
        "section_types": used_vocab,
        "held_out_macro_f1": round(float(ev["macro_f1"]), 6),
        "per_move_f1": per_move,
        "wall_time_s": wall_s,
    }


def _fork_worker(task: tuple[str, str, bool, bool]) -> dict[str, Any]:
    model_name, arm_name, use_neighbours, use_section = task
    state = _FORK_STATE
    return _run_single_arm(
        model_name,
        arm_name,
        use_neighbours,
        use_section,
        train_rows=state["train_rows"],
        held_out_rows=state["held_out_rows"],
        vectors=state["vectors"],
        context=state["context"],
        vocab=state["vocab"],
        seed=state["seed"],
        model_kwargs=state["model_configs"][model_name],
    )


def run_context_ablation(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    data_dir: Path | str = DEFAULT_DISTILL_DIR,
    out_dir: Path | str = DEFAULT_PT03_OUT_DIR,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    margin: float = 0.0,
    logreg_epochs: int = 20,
    mlp_epochs: int = 15,
    hidden_size: int = 16,
    learning_rate: float = 0.5,
    l2: float = 1e-4,
    workers: int = 1,
) -> dict[str, Any]:
    """Run the 4-arm PT-03 context ablation for both logreg and mlp and write atomic summary JSON."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive int, got {workers!r}")

    data_root = Path(data_dir)
    labels_path = validate_public_input_path(data_root / "labels.jsonl")
    documents_path = validate_public_input_path(data_root / "documents.jsonl")
    vectors_path = validate_public_input_path(data_root / "vectors.jsonl")
    safe_out = validate_safe_out_dir(out_dir)
    safe_out.mkdir(parents=True, exist_ok=True)

    t_total_start = time.perf_counter()

    context_path = safe_out / "context.jsonl"
    context_stats = build_context_jsonl(
        public_jsonl=public_jsonl,
        documents_jsonl=documents_path,
        out_path=context_path,
    )

    raw_candidates = list(CandidateLabelStore(str(labels_path)).iter_candidates())
    adapted_candidates = [
        {
            "node_id": rec["node_id"],
            "label": rec["label"],
            "source": "slow_layer" if rec.get("source") == "llm_consensus" else rec.get("source"),
            **({"model_version": rec["model_version"]} if "model_version" in rec else {}),
            **({"timestamp": rec["timestamp"]} if "timestamp" in rec else {}),
        }
        for rec in raw_candidates
    ]
    split = build_training_set(
        adapted_candidates,
        load_document_map(str(documents_path)),
        held_out_fraction=held_out_fraction,
        seed=seed,
    )
    train_rows = split["train"]
    held_out_rows = split["held_out"]

    all_rows = list(train_rows) + list(held_out_rows)
    expert_count = sum(1 for row in all_rows if row[3] == "expert")
    if expert_count != 0:
        raise ValueError(
            f"expected LLM-built provisional labels only (expert_count=0), found {expert_count}"
        )

    wanted = {row[0] for row in all_rows}
    context = load_context(str(context_path), wanted)
    missing_ctx = sorted(wanted - context.keys())
    if missing_ctx:
        raise ValueError(f"node {missing_ctx[0]!r} has no context record")

    needed = set(wanted)
    needed |= {
        rec[side]
        for rec in context.values()
        for side in ("prev", "next")
        if rec[side] is not None
    }
    vectors = load_vectors(str(vectors_path), needed)
    missing_vec = sorted(wanted - vectors.keys())
    if missing_vec:
        raise ValueError(f"node {missing_vec[0]!r} has no vector")

    sample_vec = next(iter(vectors.values()))
    embedding_dim = len(sample_vec)

    vocab = section_vocab(train_rows, context)

    model_configs: dict[str, dict[str, Any]] = {
        "logreg": {
            "epochs": logreg_epochs,
            "learning_rate": learning_rate,
            "l2": l2,
        },
        "mlp": {
            "hidden": hidden_size,
            "epochs": mlp_epochs,
            "learning_rate": learning_rate,
            "l2": l2,
        },
    }

    # Schedule 3072-dim neighbour arms first so parallel workers balance cleanly in 2 waves.
    tasks: list[tuple[str, str, bool, bool]] = []
    for use_nb_first in (True, False):
        for model_name in ("logreg", "mlp"):
            for arm_name, use_nb, use_sec in ARM_SPECS:
                if use_nb is use_nb_first:
                    tasks.append((model_name, arm_name, use_nb, use_sec))

    raw_results: dict[tuple[str, str], dict[str, Any]] = {}
    if workers > 1 and hasattr(os, "fork"):
        _FORK_STATE.clear()
        _FORK_STATE.update(
            {
                "train_rows": train_rows,
                "held_out_rows": held_out_rows,
                "vectors": vectors,
                "context": context,
                "vocab": vocab,
                "seed": seed,
                "model_configs": model_configs,
            }
        )
        try:
            mp_ctx = multiprocessing.get_context("fork")
            max_w = min(workers, len(tasks))
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max_w, mp_context=mp_ctx
            ) as pool:
                for res in pool.map(_fork_worker, tasks):
                    raw_results[(res["model"], res["arm"])] = res
        finally:
            _FORK_STATE.clear()
    else:
        for model_name, arm_name, use_nb, use_sec in tasks:
            res = _run_single_arm(
                model_name,
                arm_name,
                use_nb,
                use_sec,
                train_rows=train_rows,
                held_out_rows=held_out_rows,
                vectors=vectors,
                context=context,
                vocab=vocab,
                seed=seed,
                model_kwargs=model_configs[model_name],
            )
            raw_results[(model_name, arm_name)] = res

    models_summary: dict[str, Any] = {}
    for model_name in ("logreg", "mlp"):
        base_f1 = raw_results[(model_name, "baseline")]["held_out_macro_f1"]
        arms_out: dict[str, Any] = {}
        best_arm: str | None = None
        best_delta: float | None = None
        for arm_name, _, _ in ARM_SPECS:
            res = raw_results[(model_name, arm_name)]
            if arm_name == "baseline":
                delta = 0.0
                verdict = "baseline"
            else:
                delta = round(res["held_out_macro_f1"] - base_f1, 6)
                verdict = "keep" if delta > margin else "drop"
                if best_delta is None or delta > best_delta:
                    best_delta = delta
                    best_arm = arm_name
            arms_out[arm_name] = {
                "use_neighbours": res["use_neighbours"],
                "use_section": res["use_section"],
                "feature_dim": res["feature_dim"],
                "section_types": res["section_types"],
                "held_out_macro_f1": res["held_out_macro_f1"],
                "delta_vs_baseline": delta,
                "verdict": verdict,
                "wall_time_s": res["wall_time_s"],
                "per_move_f1": res["per_move_f1"],
            }
        models_summary[model_name] = {
            "config": dict(model_configs[model_name]),
            "arms": arms_out,
            "best_context_arm": best_arm,
            "best_delta_vs_baseline": best_delta,
            "overall_verdict": (
                "keep" if (best_delta is not None and best_delta > margin) else "drop"
            ),
        }

    total_wall_s = round(time.perf_counter() - t_total_start, 4)

    summary: dict[str, Any] = {
        "schema": "pt03-live-context-ablation/1",
        "basis": (
            "LLM-built (serve-bundle / BGE-M3 on public open-license OOD docs, "
            "provisional, no expert judgment)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": expert_count,
        "offline": True,
        "seed": seed,
        "held_out_fraction": held_out_fraction,
        "margin": margin,
        "workers": workers,
        "embedding_dim": embedding_dim,
        "train_section_vocab": vocab,
        "split": {
            "train": {
                "documents": len({r[1] for r in train_rows}),
                "examples": len(train_rows),
            },
            "held_out": {
                "documents": len({r[1] for r in held_out_rows}),
                "examples": len(held_out_rows),
            },
        },
        "context_map": context_stats,
        "models": models_summary,
        "total_wall_time_s": total_wall_s,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "thread_caps": _thread_caps_env(),
        "inputs": {
            "labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
            },
            "documents_jsonl": {
                "path": str(documents_path),
                "sha256": _sha256_file(documents_path),
            },
            "vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
            },
        },
        "computed_at": _utc_now_iso(),
    }

    summary_path = safe_out / "ablation_summary.json"
    _write_json_atomic(summary_path, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.live_context_ablation")
    parser.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    parser.add_argument("--data-dir", default=str(DEFAULT_DISTILL_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_PT03_OUT_DIR))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", type=float, default=0.2)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--logreg-epochs", type=int, default=20)
    parser.add_argument("--mlp-epochs", type=int, default=15)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    summary = run_context_ablation(
        public_jsonl=args.public_jsonl,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        held_out_fraction=args.held_out,
        margin=args.margin,
        logreg_epochs=args.logreg_epochs,
        mlp_epochs=args.mlp_epochs,
        hidden_size=args.hidden_size,
        learning_rate=args.lr,
        l2=args.l2,
        workers=args.workers,
    )
    compact = {
        "schema": summary["schema"],
        "reference_provenance": summary["reference_provenance"],
        "expert_count": summary["expert_count"],
        "split": summary["split"],
        "total_wall_time_s": summary["total_wall_time_s"],
        "gq_lease_id": summary["gq_lease_id"],
        "models": {
            m: {
                "overall_verdict": mb["overall_verdict"],
                "best_context_arm": mb["best_context_arm"],
                "best_delta_vs_baseline": mb["best_delta_vs_baseline"],
                "arms": {
                    a: {
                        "feature_dim": ab["feature_dim"],
                        "held_out_macro_f1": ab["held_out_macro_f1"],
                        "delta_vs_baseline": ab["delta_vs_baseline"],
                        "verdict": ab["verdict"],
                        "wall_time_s": ab["wall_time_s"],
                    }
                    for a, ab in mb["arms"].items()
                },
            }
            for m, mb in summary["models"].items()
        },
    }
    json.dump(compact, sys.stdout, sort_keys=True, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
