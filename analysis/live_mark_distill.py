"""DS-03 / DS-04 live 8-mark distillation runner (PT-02..PT-05, D-170, D-191, D-194).

Distills all 8 G-04 passed binary marks (``show_provisional`` mode, D-194 / D-191
Option A) onto existing public open-license ``BAAI/bge-m3`` (1024-dim) sentence
embeddings (read-only ``--vectors-dir``) using ``mv135p-r313/bundle``
(``ModernBERT-large``, ``bf16`` on CUDA under ``gq``):

1. ``prepare`` (GPU, ``TRAIN_PYTHON`` under a ``gq`` lease):
   - Loads ``BundleMetadata`` via ``analysis.bundle_fast_path.load_bundle_metadata``
     and verifies all 8 G-04 marks and D-191 override ``states_own_conclusion == 0.5``.
   - Loads public open-license sentences via ``analysis.live_distill.load_public_sentences``
     and verifies exact ``node_id`` alignment with ``<vectors_dir>/documents.jsonl``.
   - Runs ``mv135p-r313/bundle`` (``bf16`` on CUDA, ``local_files_only=True``) or an
     injected ``score_marks_fn`` to obtain per-sentence logits for all 8 marks, applies
     ``apply_mark_thresholds``, and writes ``<out>/labels_<mark>.jsonl`` plus atomic
     counts-only ``<out>/prepare_marks_summary.json``.

2. ``run`` (CPU, Gate Python under a ``gq`` lease):
   - Reads ``documents.jsonl`` and ``vectors.jsonl`` from ``--vectors-dir`` (read-only).
   - For each mark, runs ``analysis.distill_scheduler.run_distillation_cycle``
     (``logreg`` + PT-04 ``TemperatureScaling`` + PT-05 ONNX export + ``OnnxClassifier``
     CPU verification), computes held-out ``macro_f1``, ``present`` P/R/F1/support,
     ``ece_before``/``ece_after``, DS-04 ``DisagreementMonitor`` drift, and single-sentence
     CPU ONNX latency (< 5.0 ms/sent).
   - Benchmarks combined sequential 8-mark CPU ONNX inference over 200 real vectors and
     writes atomic counts-only ``<out>/distill_marks_summary.json``.

Invariants upheld:
- D-170: strictly ``"llm_built"`` provenance (``expert_count=0``); ``"expert"`` forbidden.
- I2: sentence-level vectors only.
- I4: all signals carry confidence, method_ref, and layer; ``_REGISTRY`` untouched.
- I6: no signal flag or gate is changed or enabled.
- I8: no aggregate rating across marks in any output payload.
- I9: strictly offline (``local_files_only=True``, ``HF_HUB_OFFLINE=1``); zero top-level
  imports of ``torch``, ``transformers``, ``safetensors``, ``onnxruntime``, or ``numpy``.

Connections / scale:
- CLI entrypoint for live 8-mark distillation runs; unwired in ``service/`` and editor
  shell by design under I6.
- Reads ``vectors.jsonl`` once in ``run`` and reuses vectors across all 8 marks (100k-node
  bound untested).
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_BUNDLE_DIR = Path("/work/embed-write/output/moves/mv135p-r313/bundle")
DEFAULT_VECTORS_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/distill-marks-r313")

ALL_G04_MARKS: tuple[str, ...] = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
    "states_own_conclusion",
)

THRESHOLD_GRID: tuple[float, ...] = (
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85,
)

_BASIS_TEXT = (
    "LLM-built provisional (mv135p-r313/bundle on public open-license OOD docs "
    "with BGE-M3 embeddings, no expert judgment)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_read_only_vectors_dir(vectors_dir: Path | str) -> Path:
    from analysis.live_distill import _has_forbidden_path_token

    resolved = Path(vectors_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused vectors_dir {vectors_dir}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_dir():
        raise ValueError(f"vectors_dir does not exist: {resolved}")
    return resolved


def _validate_mark_out_dir(
    out_dir: Path | str,
    *,
    vectors_dir: Path | str | None = None,
    baseline_dir: Path | str | None = None,
) -> Path:
    from analysis.live_distill import validate_safe_out_dir

    safe_out = validate_safe_out_dir(out_dir)
    if safe_out == DEFAULT_VECTORS_DIR.resolve():
        raise ValueError(
            f"refused: output path {out_dir} targets read-only vectors directory "
            f"{DEFAULT_VECTORS_DIR}"
        )
    if vectors_dir is not None and safe_out == Path(vectors_dir).resolve():
        raise ValueError(
            f"refused: output path {out_dir} targets read-only vectors directory "
            f"{vectors_dir}"
        )
    if baseline_dir is not None and safe_out == Path(baseline_dir).resolve():
        raise ValueError(
            f"refused: output path {out_dir} targets read-only baseline directory "
            f"{baseline_dir}"
        )
    return safe_out


def _verify_node_alignment(
    sentences: Sequence[Any],
    documents_jsonl: Path,
) -> None:
    """Verify exact ordered node_id and document_id alignment with documents.jsonl."""
    if not documents_jsonl.is_file():
        raise ValueError(f"missing documents.jsonl in vectors_dir: {documents_jsonl}")

    doc_nodes: list[tuple[str, str]] = []
    with documents_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{documents_jsonl}: line {lineno}: invalid JSON: {exc}"
                ) from None
            if not isinstance(rec, dict) or "node_id" not in rec or "document_id" not in rec:
                raise ValueError(
                    f"{documents_jsonl}: line {lineno}: expected node_id and document_id"
                )
            doc_nodes.append((str(rec["node_id"]), str(rec["document_id"])))

    if len(doc_nodes) != len(sentences):
        raise ValueError(
            f"node alignment mismatch: public sentences count {len(sentences)} != "
            f"documents.jsonl count {len(doc_nodes)}"
        )

    for idx, (sent, (doc_nid, doc_did)) in enumerate(zip(sentences, doc_nodes, strict=True)):
        if sent.node_id != doc_nid or sent.document_id != doc_did:
            raise ValueError(
                f"node alignment mismatch at index {idx}: "
                f"public=({sent.node_id!r}, {sent.document_id!r}) != "
                f"documents.jsonl=({doc_nid!r}, {doc_did!r})"
            )


def _classify_marks_bundle_cuda(
    sentences: Sequence[Any],
    metadata: Any,
    *,
    precision: str = "bf16",
) -> tuple[dict[str, list[list[float]]], dict[str, Any]]:
    """Lazy-import GPU ModernBERT-large serve-bundle 8-mark classification (offline)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import tokenizers
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for _classify_marks_bundle_cuda")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    bdir = metadata.bundle_dir
    attention = str(metadata.encoder.get("attention", "sdpa"))
    max_tokens = int(metadata.input_config.get("max_tokens", 2048))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(bdir, local_files_only=True)
    encoder = AutoModel.from_config(config, dtype=torch.float32, attn_implementation=attention)
    head_classes: dict[str, int] = {
        "role": len(metadata.role_classes),
        **{m: 2 for m in metadata.marks},
    }

    class _MultiHeadTagger(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(metadata.dropout)
            self.heads = torch.nn.ModuleDict(
                {
                    h: torch.nn.Linear(encoder.config.hidden_size, n_cls)
                    for h, n_cls in head_classes.items()
                }
            )

        def forward(
            self, ids: torch.Tensor, marks: torch.Tensor, use_bf16: bool
        ) -> dict[str, torch.Tensor]:
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
            pooled = self.drop(states[marks].float())
            return {h: layer(pooled) for h, layer in self.heads.items()}

    net = _MultiHeadTagger()
    weights_path = bdir / "model.safetensors"
    if not weights_path.is_file():
        raise ValueError(f"missing model.safetensors in {bdir}")
    state = load_file(str(weights_path), device="cpu")
    net.load_state_dict(state, strict=True)
    del state

    net = net.to(device)
    net.eval()
    tok = tokenizers.Tokenizer.from_file(str(bdir / "tokenizer.json"))
    raw_cls_id = getattr(config, "cls_token_id", None)
    raw_sep_id = getattr(config, "sep_token_id", None)
    cls_id = int(50281 if raw_cls_id is None else raw_cls_id)
    sep_id = int(50282 if raw_sep_id is None else raw_sep_id)
    t_load = time.perf_counter() - t0

    # Group consecutive sentences by (document_id, section_id, paragraph_index)
    groups: list[list[int]] = []
    last_key: tuple[str, str, int] | None = None
    for idx, sent in enumerate(sentences):
        key = (sent.document_id, sent.section_id, sent.paragraph_index)
        if key != last_key:
            groups.append([idx])
            last_key = key
        else:
            groups[-1].append(idx)

    mark_logits_out: dict[str, list[list[float]]] = {
        m: [[] for _ in range(len(sentences))] for m in metadata.marks
    }
    use_bf16 = precision == "bf16"
    max_sent_tokens = max(1, max_tokens - 2)
    n_windows = 0

    t_infer_start = time.perf_counter()
    with torch.inference_mode():
        for grp in groups:
            ids_list: list[int] = [cls_id]
            marks_list: list[int] = []
            win_indices: list[int] = []

            def _flush() -> None:
                nonlocal n_windows
                if not win_indices:
                    return
                ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
                marks_t = torch.tensor(marks_list, dtype=torch.long, device=device)
                out_map = net(ids_t, marks_t, use_bf16)
                for m in metadata.marks:
                    logits_cpu = out_map[m].detach().cpu().tolist()
                    for s_i, row_logits in zip(win_indices, logits_cpu, strict=True):
                        mark_logits_out[m][s_i] = [float(v) for v in row_logits]
                n_windows += 1

            for s_i in grp:
                s_ids = tok.encode(sentences[s_i].text, add_special_tokens=False).ids
                if len(s_ids) > max_sent_tokens:
                    s_ids = s_ids[:max_sent_tokens]
                if win_indices and len(ids_list) + len(s_ids) + 1 > max_tokens:
                    _flush()
                    ids_list = [cls_id]
                    marks_list = []
                    win_indices = []
                ids_list.extend(s_ids)
                ids_list.append(sep_id)
                marks_list.append(len(ids_list) - 1)
                win_indices.append(s_i)
            _flush()

    torch.cuda.synchronize(device)
    t_infer = time.perf_counter() - t_infer_start
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)

    del net, encoder, tok
    torch.cuda.empty_cache()

    return mark_logits_out, {
        "bundle_sha256": metadata.bundle_sha256,
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "windows": n_windows,
        "load_s": round(t_load, 4),
        "infer_s": round(t_infer, 4),
        "peak_vram_mb": peak_vram_mb,
    }


def _validate_bundle_marks(metadata: Any) -> None:
    missing = [m for m in ALL_G04_MARKS if m not in metadata.marks]
    if missing:
        raise ValueError(f"bundle metadata missing G-04 marks: {missing}")
    soc_thr = metadata.mark_thresholds.get("states_own_conclusion")
    if soc_thr != 0.5:
        raise ValueError(
            f"expected D-191 threshold states_own_conclusion == 0.5, got {soc_thr!r}"
        )


def prepare_mark_dataset(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    vectors_dir: Path | str = DEFAULT_VECTORS_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    label_source: str = "llm_consensus",
    precision: str = "bf16",
    max_sentences: int | None = None,
    score_marks_fn: Callable[[list[str]], Mapping[str, Sequence[Any]]] | None = None,
    bundle_metadata: Any | None = None,
) -> dict[str, Any]:
    """Generate DS-01 per-mark JSONL labels aligned with existing BGE-M3 vectors."""
    from analysis.bundle_fast_path import apply_mark_thresholds, load_bundle_metadata
    from analysis.live_distill import (
        _sha256_file,
        _thread_caps_env,
        _write_json_atomic,
        _write_jsonl_atomic,
        load_public_sentences,
        validate_label_source,
        validate_public_input_path,
    )

    validated_source = validate_label_source(label_source)
    safe_out = _validate_mark_out_dir(out_dir, vectors_dir=vectors_dir)
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_vectors_dir = _validate_read_only_vectors_dir(vectors_dir)

    metadata = (
        bundle_metadata
        if bundle_metadata is not None
        else load_bundle_metadata(bundle_dir)
    )
    _validate_bundle_marks(metadata)

    sentences, input_stats = load_public_sentences(
        resolved_public, max_sentences=max_sentences
    )
    _verify_node_alignment(sentences, resolved_vectors_dir / "documents.jsonl")

    t_start = time.perf_counter()
    texts = [s.text for s in sentences]

    if score_marks_fn is not None:
        t_inf0 = time.perf_counter()
        raw_marks = score_marks_fn(texts)
        if not isinstance(raw_marks, Mapping):
            raise ValueError("injected score_marks_fn must return a mapping of mark -> logits")
        mark_logits: dict[str, list[Any]] = {}
        for m in metadata.marks:
            if m not in raw_marks:
                raise ValueError(f"injected score_marks_fn missing mark {m!r}")
            vals = list(raw_marks[m])
            if len(vals) != len(sentences):
                raise ValueError(
                    f"mark {m!r} logits count {len(vals)} != sentence count {len(sentences)}"
                )
            mark_logits[m] = vals
        bundle_info: dict[str, Any] = {
            "bundle_sha256": metadata.bundle_sha256,
            "precision": "injected",
            "device": "cpu",
            "card": "injected",
            "windows": 1,
            "load_s": 0.0,
            "infer_s": round(time.perf_counter() - t_inf0, 4),
            "peak_vram_mb": 0.0,
        }
    else:
        mark_logits, bundle_info = _classify_marks_bundle_cuda(
            sentences,
            metadata,
            precision=precision,
        )

    model_version = f"mv135p-r313-bundle:{metadata.bundle_sha256[:12]}"
    base_ts = float(int(time.time()))

    per_mark_records: dict[str, list[dict[str, Any]]] = {m: [] for m in metadata.marks}
    present_counts: dict[str, int] = {m: 0 for m in metadata.marks}
    absent_counts: dict[str, int] = {m: 0 for m in metadata.marks}

    for idx, sent in enumerate(sentences):
        row_raw = {m: mark_logits[m][idx] for m in metadata.marks}
        calibrated = apply_mark_thresholds(
            row_raw,
            temperatures=metadata.temperatures,
            thresholds=metadata.mark_thresholds,
            is_logits=True,
        )
        ts = base_ts + idx * 0.001
        for m in metadata.marks:
            is_pos = bool(calibrated[m]["positive"])
            if is_pos:
                present_counts[m] += 1
                lbl = "present"
            else:
                absent_counts[m] += 1
                lbl = "absent"
            per_mark_records[m].append(
                {
                    "node_id": sent.node_id,
                    "label": lbl,
                    "source": validated_source,
                    "model_version": model_version,
                    "timestamp": ts,
                }
            )

    safe_out.mkdir(parents=True, exist_ok=True)
    n_total = len(sentences)
    marks_summary: dict[str, Any] = {}
    for m in metadata.marks:
        lbl_path = safe_out / f"labels_{m}.jsonl"
        _write_jsonl_atomic(lbl_path, per_mark_records[m])
        p_cnt = present_counts[m]
        a_cnt = absent_counts[m]
        marks_summary[m] = {
            "present_count": p_cnt,
            "absent_count": a_cnt,
            "positive_rate": round(p_cnt / n_total, 6) if n_total else 0.0,
            "threshold": float(metadata.mark_thresholds[m]),
            "temperature": float(metadata.temperatures[m]),
            "path": str(lbl_path),
            "sha256": _sha256_file(lbl_path),
            "bytes": lbl_path.stat().st_size,
        }

    elapsed_s = round(time.perf_counter() - t_start, 4)
    summary: dict[str, Any] = {
        "schema": "ds03-live-mark-distill-prepare/1",
        "basis": _BASIS_TEXT,
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "label_source": validated_source,
        "model_version": model_version,
        "bundle_sha256": metadata.bundle_sha256,
        "d191_overrides_applied": dict(metadata.applied_overrides),
        "bundle": bundle_info,
        "peak_vram_mb": float(bundle_info["peak_vram_mb"]),
        "elapsed_s": elapsed_s,
        "counts": input_stats,
        "vectors_dir_read_only": str(resolved_vectors_dir),
        "marks": marks_summary,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "thread_caps": _thread_caps_env(),
        "offline": True,
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "prepare_marks_summary.json", summary)
    return summary


def _compute_present_metrics(
    gold_labels: Sequence[str],
    pred_labels: Sequence[str],
) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for gold, pred in zip(gold_labels, pred_labels, strict=True):
        if gold == "present" and pred == "present":
            tp += 1
        elif gold != "present" and pred == "present":
            fp += 1
        elif gold == "present" and pred != "present":
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "support": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _tune_present_threshold_train_only(
    train_rows: Sequence[tuple[str, str, str, str]],
    vectors: Mapping[str, Sequence[float]],
    *,
    model_type: str,
    hidden_size: int,
    seed: int,
    epochs: int,
    lr: float,
    l2: float,
    batch_size: int,
) -> tuple[float, dict[str, Any]]:
    """Select binary present threshold tau strictly from training docs (zero held-out leakage)."""
    from analysis.calibration import TemperatureScaling
    from analysis.classifier_head import make_model

    unique_docs = sorted({row[1] for row in train_rows})
    if len(unique_docs) < 2:
        return 0.50, {
            "tau_present": 0.50,
            "fallback": "fewer_than_2_train_docs",
            "inner_train_docs": len(unique_docs),
            "inner_val_docs": 0,
            "inner_val_examples": 0,
            "inner_val_present_f1": 0.0,
        }

    ranked_docs = sorted(
        unique_docs,
        key=lambda doc_id: (
            hashlib.sha256(f"thresh:{seed}:{doc_id}".encode("utf-8")).hexdigest(),
            doc_id,
        ),
    )
    if len(ranked_docs) >= 5:
        n_val = max(1, int(round(0.2 * len(ranked_docs))))
        n_val = min(n_val, len(ranked_docs) - 1)
    else:
        n_val = 1

    inner_val_docs = set(ranked_docs[:n_val])
    inner_train_rows = [r for r in train_rows if r[1] not in inner_val_docs]
    inner_val_rows = [r for r in train_rows if r[1] in inner_val_docs]

    inner_train_classes = {r[2] for r in inner_train_rows}
    if "present" not in inner_train_classes or len(inner_train_classes) < 2:
        return 0.50, {
            "tau_present": 0.50,
            "fallback": "single_class_inner_train",
            "inner_train_docs": len(ranked_docs) - n_val,
            "inner_val_docs": n_val,
            "inner_val_examples": len(inner_val_rows),
            "inner_val_present_f1": 0.0,
        }

    inner_model = make_model(
        model_type,
        seed=seed,
        epochs=epochs,
        learning_rate=lr,
        l2=l2,
        batch_size=batch_size,
        hidden=hidden_size,
    ).fit(inner_train_rows, vectors)

    if "present" not in inner_model.labels:
        return 0.50, {
            "tau_present": 0.50,
            "fallback": "missing_present_label",
            "inner_train_docs": len(ranked_docs) - n_val,
            "inner_val_docs": n_val,
            "inner_val_examples": len(inner_val_rows),
            "inner_val_present_f1": 0.0,
        }

    label_to_idx = {lbl: idx for idx, lbl in enumerate(inner_model.labels)}
    present_idx = label_to_idx["present"]
    raw_probs = inner_model.predict_proba(inner_val_rows, vectors)
    val_gold = [r[2] for r in inner_val_rows]
    val_targets = [label_to_idx[g] for g in val_gold if g in label_to_idx]
    if len(val_targets) == len(raw_probs) and val_targets:
        inner_cal = TemperatureScaling().fit(raw_probs, val_targets)
        cal_probs = inner_cal.apply(raw_probs)
    else:
        cal_probs = raw_probs
    p_present_list = [float(row[present_idx]) for row in cal_probs]

    best_tau = 0.50
    best_f1 = -1.0
    best_key = (1.0, 1.0, 1.0)
    for tau in THRESHOLD_GRID:
        preds = ["present" if p >= tau else "absent" for p in p_present_list]
        f1 = float(_compute_present_metrics(val_gold, preds)["f1"])
        key = (-f1, abs(tau - 0.50), tau)
        if key < best_key:
            best_key = key
            best_tau = tau
            best_f1 = f1

    return best_tau, {
        "tau_present": best_tau,
        "fallback": None,
        "inner_train_docs": len(ranked_docs) - n_val,
        "inner_val_docs": n_val,
        "inner_val_examples": len(inner_val_rows),
        "inner_val_present_f1": round(best_f1, 6),
    }


def _populate_mark_monitor(
    preds: Sequence[str],
    held_out_rows: Sequence[tuple[str, str, str, str]],
    *,
    mark: str,
    method_ref: str,
) -> Any:
    """Populate a DisagreementMonitor using registered kind='move' without mutating _REGISTRY."""
    from analysis.disagreement_monitor import DisagreementMonitor
    from analysis.signals import Signal

    monitor = DisagreementMonitor(window_size=max(200, len(held_out_rows)))
    computed_at = _utc_now_iso()
    for (node_id, _doc_id, ref_label, _src), pred_label in zip(
        held_out_rows, preds, strict=True
    ):
        prov = Signal(
            node_id=node_id,
            level="sentence",
            kind="move",
            value=f"{mark}:{pred_label}",
            confidence=0.8,
            method_ref=method_ref,
            layer="provisional",
            computed_at=computed_at,
        )
        conf = Signal(
            node_id=node_id,
            level="sentence",
            kind="move",
            value=f"{mark}:{ref_label}",
            confidence=1.0,
            method_ref="mv135p-r313-bundle-reference",
            layer="confirmed",
            computed_at=computed_at,
        )
        monitor.observe(prov, conf, content_hash=f"h:{mark}:{node_id}")
    return monitor


def _benchmark_combined_marks(
    classifiers: Sequence[Any],
    real_vectors: Sequence[Sequence[float]],
    *,
    n_sentences: int = 200,
    warmup: int = 20,
    threshold_ms: float = 5.0,
) -> dict[str, Any]:
    from analysis.live_distill import _percentile

    if not classifiers:
        raise ValueError("classifiers must not be empty")
    if not real_vectors:
        raise ValueError("real_vectors must not be empty")

    n_avail = len(real_vectors)
    for i in range(warmup):
        vec = real_vectors[i % n_avail]
        for clf in classifiers:
            clf.predict_one(vec, level="sentence")

    latencies_ms: list[float] = []
    for i in range(n_sentences):
        vec = real_vectors[(warmup + i) % n_avail]
        t0 = time.perf_counter()
        for clf in classifiers:
            clf.predict_one(vec, level="sentence")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    median_ms = _percentile(latencies_ms, 50.0)
    p95_ms = _percentile(latencies_ms, 95.0)
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    min_ms = latencies_ms[0]
    max_ms = latencies_ms[-1]
    thresh = float(threshold_ms)
    under_med = median_ms < thresh
    under_p95 = p95_ms < thresh

    return {
        "n_marks": len(classifiers),
        "n_sentences": n_sentences,
        "warmup": warmup,
        "provider": "CPUExecutionProvider",
        "intra_op_num_threads": 1,
        "threshold_ms": thresh,
        "combined_8mark_median_ms": round(median_ms, 4),
        "combined_8mark_p95_ms": round(p95_ms, 4),
        "combined_8mark_mean_ms": round(mean_ms, 4),
        "combined_8mark_min_ms": round(min_ms, 4),
        "combined_8mark_max_ms": round(max_ms, 4),
        "under_5ms_median": under_med,
        "under_5ms_p95": under_p95,
        "passed": under_med and under_p95,
    }


def run_live_mark_distillation(
    *,
    data_dir: Path | str = DEFAULT_OUT_DIR,
    vectors_dir: Path | str = DEFAULT_VECTORS_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    run_prefix: str = "r313-marks",
    marks: Sequence[str] | None = None,
    model_type: str = "logreg",
    hidden_size: int = 32,
    baseline_dir: Path | str | None = None,
    baseline_prefix: str = "r313-marks",
    tune_threshold: bool = False,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    min_reference_samples: int = 20,
    max_f1_drop: float = 0.0,
    epochs: int = 15,
    lr: float = 0.5,
    l2: float = 1e-4,
    batch_size: int = 32,
    bench_sentences: int = 200,
    bench_warmup: int = 20,
    threshold_ms: float = 5.0,
    reference_sources: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Distill calibrated CPU ONNX binary heads for all selected G-04 marks."""
    from analysis.classifier_head import load_vectors
    from analysis.distill_scheduler import DistillConfig, run_distillation_cycle
    from analysis.label_store import CandidateLabelStore
    from analysis.live_distill import (
        _extract_onnx_calibration_ece,
        _has_forbidden_path_token,
        _sha256_file,
        _thread_caps_env,
        _write_json_atomic,
        benchmark_onnx_on_real_vectors,
    )
    from analysis.onnx_export import OnnxClassifier
    from analysis.retrain_gate import (
        DEFAULT_REFERENCE_SOURCES,
        build_drift_report,
        compute_macro_f1,
    )
    from analysis.training_set import build_training_set, load_document_map

    if model_type not in ("logreg", "mlp"):
        raise ValueError(f"unsupported model_type {model_type!r}; expected 'logreg' or 'mlp'")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 1:
        raise ValueError(f"hidden_size must be a positive int, got {hidden_size!r}")

    safe_out = _validate_mark_out_dir(
        out_dir,
        vectors_dir=vectors_dir,
        baseline_dir=baseline_dir,
    )
    resolved_vectors_dir = _validate_read_only_vectors_dir(vectors_dir)
    resolved_data_dir = Path(data_dir).resolve()
    bad_data_tok = _has_forbidden_path_token(resolved_data_dir)
    if bad_data_tok is not None:
        raise ValueError(
            f"refused data_dir {data_dir}: contains forbidden private token {bad_data_tok!r}"
        )

    resolved_baseline_dir: Path | None = None
    if baseline_dir is not None:
        resolved_baseline_dir = Path(baseline_dir).resolve()
        bad_base_tok = _has_forbidden_path_token(resolved_baseline_dir)
        if bad_base_tok is not None:
            raise ValueError(
                f"refused baseline_dir {baseline_dir}: contains forbidden private token "
                f"{bad_base_tok!r}"
            )
        if not resolved_baseline_dir.is_dir():
            raise ValueError(f"baseline_dir does not exist: {resolved_baseline_dir}")

    marks_to_run = tuple(marks) if marks is not None else ALL_G04_MARKS
    if not marks_to_run:
        raise ValueError("marks must be non-empty")
    unknown_marks = [m for m in marks_to_run if m not in ALL_G04_MARKS]
    if unknown_marks:
        raise ValueError(f"unknown mark(s) {unknown_marks}; expected subset of {ALL_G04_MARKS}")

    ref_sources = (
        tuple(reference_sources)
        if reference_sources is not None
        else DEFAULT_REFERENCE_SOURCES
    )

    docs_path = resolved_vectors_dir / "documents.jsonl"
    vecs_path = resolved_vectors_dir / "vectors.jsonl"
    for req in (docs_path, vecs_path):
        if not req.is_file():
            raise ValueError(f"missing read-only vector input: {req}")

    t_total_start = time.perf_counter()
    document_of = load_document_map(str(docs_path))
    wanted = set(document_of.keys())
    vectors = load_vectors(str(vecs_path), wanted)

    loaded_clfs: list[Any] = []
    bench_vecs: list[Sequence[float]] | None = None
    marks_results: dict[str, Any] = {}
    total_expert_count = 0

    for mark in marks_to_run:
        labels_path = resolved_data_dir / f"labels_{mark}.jsonl"
        if not labels_path.is_file():
            raise ValueError(f"missing prepared mark labels file: {labels_path}")

        label_store = CandidateLabelStore(str(labels_path))
        raw_candidates = list(label_store.iter_candidates())
        adapted = [
            {
                "node_id": rec["node_id"],
                "label": rec["label"],
                "source": "slow_layer" if rec["source"] == "llm_consensus" else rec["source"],
                **({"model_version": rec["model_version"]} if "model_version" in rec else {}),
                **({"timestamp": rec["timestamp"]} if "timestamp" in rec else {}),
            }
            for rec in raw_candidates
        ]
        split = build_training_set(
            adapted,
            document_of,
            held_out_fraction=held_out_fraction,
            seed=seed,
        )
        train_rows = split["train"]
        held_out_rows = split["held_out"]
        held_out_vecs = [vectors[r[0]] for r in held_out_rows]
        if bench_vecs is None:
            bench_vecs = held_out_vecs

        baseline_onnx_path: Path | None = None
        baseline_clf: Any | None = None
        if resolved_baseline_dir is not None:
            candidate_base = resolved_baseline_dir / f"{baseline_prefix}-{mark}.onnx"
            if candidate_base.is_file():
                baseline_onnx_path = candidate_base
                baseline_clf = OnnxClassifier.load(baseline_onnx_path, intra_op_num_threads=1)

        retrain_id = f"{run_prefix}-{mark}"
        cfg = DistillConfig(
            retrain_id=retrain_id,
            model_type=model_type,
            seed=seed,
            held_out_fraction=held_out_fraction,
            min_reference_samples=min_reference_samples,
            max_f1_drop=max_f1_drop,
            calibrate_temperature=True,
            export_onnx_on_adopt=True,
            hidden_size=hidden_size,
            epochs=epochs,
            lr=lr,
            l2=l2,
        )

        # Before monitor: baseline ONNX if provided, else untrained all-absent baseline
        if baseline_clf is not None:
            before_preds = baseline_clf.predict(held_out_vecs, level="sentence")
            before_method_ref = f"{baseline_prefix}-{mark}:baseline"
        else:
            before_preds = ["absent"] * len(held_out_rows)
            before_method_ref = f"{retrain_id}:untrained-baseline"

        before_monitor = _populate_mark_monitor(
            before_preds,
            held_out_rows,
            mark=mark,
            method_ref=before_method_ref,
        )

        t_mark_start = time.perf_counter()
        record = run_distillation_cycle(
            config=cfg,
            document_of=document_of,
            vectors=vectors,
            label_store=label_store,
            baseline_model=baseline_clf,
            out_dir=safe_out,
            before_monitor=before_monitor,
            reference_sources=ref_sources,
            batch_size=batch_size,
        )
        mark_duration_s = round(time.perf_counter() - t_mark_start, 4)

        if record.adopted and record.onnx_path is not None:
            active_onnx_path = Path(record.onnx_path)
            active_onnx_sha256 = record.onnx_sha256
            active_clf = OnnxClassifier.load(active_onnx_path, intra_op_num_threads=1)
            active_source = "candidate"
        elif baseline_clf is not None and baseline_onnx_path is not None:
            active_onnx_path = baseline_onnx_path
            active_onnx_sha256 = _sha256_file(baseline_onnx_path)
            active_clf = baseline_clf
            active_source = "baseline"
        else:
            raise RuntimeError(
                f"mark {mark!r} distillation did not adopt/export ONNX: {record.reason}"
            )

        total_expert_count += int(record.expert_count)
        loaded_clfs.append(active_clf)

        gold_labels = [r[2] for r in held_out_rows]
        truth_map = {r[0]: r[2] for r in held_out_rows}
        pred_labels = active_clf.predict(held_out_vecs, level="sentence")
        pred_map = {r[0]: pred for r, pred in zip(held_out_rows, pred_labels, strict=True)}
        present_metrics = _compute_present_metrics(gold_labels, pred_labels)
        active_macro_f1 = round(compute_macro_f1(truth_map, pred_map).macro_f1, 6)

        calibration = _extract_onnx_calibration_ece(
            active_onnx_path,
            active_clf,
            held_out_rows,
            vectors,
        )
        after_monitor = _populate_mark_monitor(
            pred_labels,
            held_out_rows,
            mark=mark,
            method_ref=retrain_id if active_source == "candidate" else f"{baseline_prefix}-{mark}",
        )
        drift_report = build_drift_report(
            retrain_id,
            record.adopted,
            before_monitor.snapshot(),
            after_monitor.snapshot(),
        ).to_payload()

        onnx_bench = benchmark_onnx_on_real_vectors(
            active_clf,
            bench_vecs,
            n_sentences=bench_sentences,
            warmup=bench_warmup,
            threshold_ms=threshold_ms,
        )

        pos_held_out = sum(1 for lbl in gold_labels if lbl == "present")
        mark_entry: dict[str, Any] = {
            "duration_s": mark_duration_s,
            "adopted": bool(record.adopted),
            "active_source": active_source,
            "baseline_onnx_path": str(baseline_onnx_path) if baseline_onnx_path is not None else None,
            "baseline_f1": round(float(record.baseline_macro_f1), 6),
            "candidate_f1": round(float(record.candidate_macro_f1), 6),
            "f1_delta": round(float(record.f1_delta), 6),
            "positive_rate_held_out": round(
                pos_held_out / len(gold_labels), 6
            ) if gold_labels else 0.0,
            "present_precision": present_metrics["precision"],
            "present_recall": present_metrics["recall"],
            "present_f1": present_metrics["f1"],
            "macro_f1": active_macro_f1,
            "record": record.to_payload(),
            "present_metrics": present_metrics,
            "calibration": calibration,
            "drift_report": drift_report,
            "onnx_benchmark": onnx_bench,
            "onnx_path": str(active_onnx_path),
            "onnx_sha256": active_onnx_sha256,
        }

        if tune_threshold:
            tau_present, tune_info = _tune_present_threshold_train_only(
                train_rows,
                vectors,
                model_type=model_type,
                hidden_size=hidden_size,
                seed=seed,
                epochs=epochs,
                lr=lr,
                l2=l2,
                batch_size=batch_size,
            )
            held_out_probs = active_clf.predict_proba(held_out_vecs, level="sentence")
            if "present" in active_clf.labels:
                p_idx = active_clf.labels.index("present")
                tuned_preds = [
                    "present" if float(p[p_idx]) >= tau_present else "absent"
                    for p in held_out_probs
                ]
            else:
                tuned_preds = list(pred_labels)
            tuned_pm = _compute_present_metrics(gold_labels, tuned_preds)
            tuned_pred_map = {
                r[0]: pred for r, pred in zip(held_out_rows, tuned_preds, strict=True)
            }
            tuned_macro_f1 = round(compute_macro_f1(truth_map, tuned_pred_map).macro_f1, 6)
            mark_entry.update(
                {
                    "tuned_threshold": float(tau_present),
                    "tuned_present_precision": tuned_pm["precision"],
                    "tuned_present_recall": tuned_pm["recall"],
                    "tuned_present_f1": tuned_pm["f1"],
                    "tuned_macro_f1": tuned_macro_f1,
                    "threshold_tuning": tune_info,
                }
            )

        marks_results[mark] = mark_entry

    if bench_vecs is None:
        raise RuntimeError("no held-out vectors available for combined benchmark")

    combined_bench = _benchmark_combined_marks(
        loaded_clfs,
        bench_vecs,
        n_sentences=bench_sentences,
        warmup=bench_warmup,
        threshold_ms=threshold_ms,
    )

    total_s = round(time.perf_counter() - t_total_start, 4)
    summary: dict[str, Any] = {
        "schema": "ds03-live-mark-distill-run/1",
        "basis": _BASIS_TEXT,
        "reference_provenance": "llm_built",
        "expert_count": total_expert_count,
        "config": {
            "run_prefix": run_prefix,
            "marks": list(marks_to_run),
            "model_type": model_type,
            "hidden_size": hidden_size,
            "baseline_dir": str(resolved_baseline_dir) if resolved_baseline_dir is not None else None,
            "baseline_prefix": baseline_prefix,
            "tune_threshold": bool(tune_threshold),
            "seed": seed,
            "held_out_fraction": held_out_fraction,
            "min_reference_samples": min_reference_samples,
            "max_f1_drop": max_f1_drop,
            "epochs": epochs,
            "lr": lr,
            "l2": l2,
            "batch_size": batch_size,
            "bench_sentences": bench_sentences,
            "bench_warmup": bench_warmup,
            "threshold_ms": threshold_ms,
            "reference_sources": list(ref_sources),
        },
        "vectors_dir_read_only": str(resolved_vectors_dir),
        "marks": marks_results,
        "combined_benchmark": combined_bench,
        "total_s": total_s,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "thread_caps": _thread_caps_env(),
        "offline": True,
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "distill_marks_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.live_mark_distill")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare",
        help="Generate 8 G-04 mark JSONL label files aligned with existing BGE-M3 vectors",
    )
    p_prep.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_prep.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    p_prep.add_argument("--vectors-dir", type=Path, default=DEFAULT_VECTORS_DIR)
    p_prep.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_prep.add_argument("--label-source", default="llm_consensus")
    p_prep.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_prep.add_argument("--max-sentences", type=int, default=None)

    p_run = sub.add_parser(
        "run",
        help="Distill calibrated CPU ONNX binary heads for all 8 G-04 marks",
    )
    p_run.add_argument("--data-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--vectors-dir", type=Path, default=DEFAULT_VECTORS_DIR)
    p_run.add_argument("--baseline-dir", type=Path, default=None)
    p_run.add_argument("--baseline-prefix", default="r313-marks")
    p_run.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--run-prefix", default="r313-marks")
    p_run.add_argument("--model", choices=("logreg", "mlp"), default="logreg")
    p_run.add_argument("--hidden-size", type=int, default=32)
    p_run.add_argument("--tune-threshold", action="store_true", default=False)
    p_run.add_argument(
        "--marks",
        default=None,
        help="Optional comma-separated subset of G-04 marks (default: all 8)",
    )
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--held-out", type=float, default=0.2)
    p_run.add_argument("--min-reference-samples", type=int, default=20)
    p_run.add_argument("--max-f1-drop", type=float, default=0.0)
    p_run.add_argument("--epochs", type=int, default=15)
    p_run.add_argument("--lr", type=float, default=0.5)
    p_run.add_argument("--l2", type=float, default=1e-4)
    p_run.add_argument("--batch-size", type=int, default=32)
    p_run.add_argument("--bench-sentences", type=int, default=200)
    p_run.add_argument("--bench-warmup", type=int, default=20)
    p_run.add_argument("--threshold-ms", type=float, default=5.0)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_mark_dataset(
                public_jsonl=args.public_jsonl,
                bundle_dir=args.bundle_dir,
                vectors_dir=args.vectors_dir,
                out_dir=args.out,
                label_source=args.label_source,
                precision=args.precision,
                max_sentences=args.max_sentences,
            )
        elif args.command == "run":
            selected_marks = (
                tuple(m.strip() for m in args.marks.split(",") if m.strip())
                if args.marks
                else None
            )
            result = run_live_mark_distillation(
                data_dir=args.data_dir,
                vectors_dir=args.vectors_dir,
                baseline_dir=args.baseline_dir,
                baseline_prefix=args.baseline_prefix,
                out_dir=args.out,
                run_prefix=args.run_prefix,
                marks=selected_marks,
                model_type=args.model,
                hidden_size=args.hidden_size,
                tune_threshold=args.tune_threshold,
                seed=args.seed,
                held_out_fraction=args.held_out,
                min_reference_samples=args.min_reference_samples,
                max_f1_drop=args.max_f1_drop,
                epochs=args.epochs,
                lr=args.lr,
                l2=args.l2,
                batch_size=args.batch_size,
                bench_sentences=args.bench_sentences,
                bench_warmup=args.bench_warmup,
                threshold_ms=args.threshold_ms,
            )
        else:
            return 2
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json.dump(result, sys.stdout, sort_keys=True, indent=2, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
