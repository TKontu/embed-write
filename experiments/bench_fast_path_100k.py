"""IR-04 100,000-word fast-path keystroke latency benchmark and report generator.

Production caller: CLI only (``python -m experiments.bench_fast_path_100k``),
unwired in product code by design. Exercises the live independent 1-sentence
embedding path recommended by IR-03 through ``SegmentationCache``,
``VectorStore`` (LMDB), ``Hierarchy``/``dirty_set`` (IR-02), ``FastPath``
(LY-01), ``LayerReconciler`` (LY-04), and ``VisibilityPolicy`` (LY-07), with
local-only ``ModernBERT-base`` weights (invariant I9) and ``Level.SENTENCE``
vectors (invariant I2).

Zero private corpus text or stored labels: all benchmark inputs are
deterministic synthetic technical-report prose. Default signal flags (I6) are
never mutated; the benchmark passes an explicit caller-owned flag map to
``FastPath`` so provisional ``move`` emission is measured honestly.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from analysis.fast_path import DirtyNode, FastPath
from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from analysis.visibility import VisibilityPolicy
from service.contract import node_hash
from service.dirty import Hierarchy, NodeRef, dirty_set
from service.normalize import l2_normalize
from service.segcache import SegmentationCache
from service.segment import SEGMENTER_ID, segment_sentences
from service.vector_store import VectorKey, VectorStore
from service.vectors import Level, LevelVector

_SUBJECTS = (
    'the local encoder', 'the incremental cache', 'the section index',
    'the revision pipeline', 'the paragraph buffer', 'the hierarchy map',
    'the vector store', 'the fast classifier', 'the dirty tracker',
    'the segment cache', 'the visibility filter', 'the reconciler state',
)
_MODIFIERS = (
    'deterministically', 'incrementally', 'locally', 'efficiently',
    'consistently', 'reliably', 'predictably', 'cleanly',
)
_VERBS = (
    'updates', 'evaluates', 'persists', 'tracks', 'normalizes',
    'partitions', 'reconciles', 'validates', 'indexes', 'refreshes',
)
_OBJECTS = (
    'single sentence embeddings', 'paragraph boundary offsets',
    'ancestor invalidation sets', 'provisional move signals',
    'content hash digests', 'normalized feature vectors',
    'bounded storage pages', 'warm latency budgets',
    'document hierarchy links', 'cached segmentation entries',
)
_CLAUSES = (
    'after a single sentence changes during active editing',
    'within bounded memory so interactive editing remains responsive',
    'without invalidating unchanged sibling sentences across the section',
    'while enforcing strict same level vector comparisons everywhere',
    'without calling external network services or loading remote weights',
    'across long technical reports exceeding one hundred thousand words',
    'before downstream panels display updated provisional annotations',
    'so background idle passes can refresh wider context independently',
)
_TAIL_NOUNS = (
    'throughput', 'stability', 'alignment', 'isolation', 'freshness',
    'granularity', 'consistency', 'responsiveness', 'precision', 'durability',
)

_MOVE_LABELS = (
    'background', 'claim', 'evidence', 'method',
    'result', 'contrast', 'limitation', 'conclusion',
)

_IGNORED_TOP_DIRS = frozenset({'output', '.agent-runs', 'data', 'corpus', 'models', 'input'})
_BUDGET_MS = 100.0
_CLASSIFIER_METHOD_REF = 'ir04-synthetic-linear-head-v1'


def _check_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive int, got {value!r}')
    return value


def _check_non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a non-negative int, got {value!r}')
    return value


def _make_sentence(rng: random.Random, index: int) -> str:
    subject = rng.choice(_SUBJECTS).capitalize()
    modifier = rng.choice(_MODIFIERS)
    verb = rng.choice(_VERBS)
    obj = rng.choice(_OBJECTS)
    clause = rng.choice(_CLAUSES)
    tail_a = rng.choice(_TAIL_NOUNS)
    tail_b = rng.choice(_TAIL_NOUNS)
    if tail_b == tail_a:
        tail_b = _TAIL_NOUNS[(_TAIL_NOUNS.index(tail_a) + 1) % len(_TAIL_NOUNS)]
    return (
        f'{subject} {modifier} {verb} {obj} {clause}, '
        f'preserving {tail_a} and {tail_b} at revision {index + 1}.'
    )


@dataclass(frozen=True)
class SyntheticSentence:
    sentence_id: str
    block_id: str
    section_id: str
    index_in_block: int
    text: str
    content_hash: str


@dataclass(frozen=True)
class SyntheticBlock:
    block_id: str
    section_id: str
    sentence_ids: tuple[str, ...]
    text: str
    content_hash: str


@dataclass(frozen=True)
class SyntheticDocument:
    target_words: int
    seed: int
    word_count: int
    section_ids: tuple[str, ...]
    blocks: tuple[SyntheticBlock, ...]
    sentences: tuple[SyntheticSentence, ...]
    nodes: tuple[NodeRef, ...]
    hierarchy: Hierarchy

    @property
    def section_count(self) -> int:
        return len(self.section_ids)

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    @property
    def sentence_count(self) -> int:
        return len(self.sentences)


def build_synthetic_document(
    target_words: int = 100_000,
    *,
    seed: int = 20261215,
) -> SyntheticDocument:
    """Build a deterministic synthetic technical report with >= target_words."""
    _check_positive_int(target_words, 'target_words')
    rng = random.Random(seed)

    section_ids: list[str] = []
    blocks: list[SyntheticBlock] = []
    sentences: list[SyntheticSentence] = []
    nodes: list[NodeRef] = []

    total_words = 0
    sec_idx = 0
    sent_global = 0

    while total_words < target_words:
        sec_id = f'sec-{sec_idx:04d}'
        section_ids.append(sec_id)
        nodes.append(NodeRef(sec_id, Level.SECTION, None))

        num_blocks = rng.randint(4, 6)
        for blk_idx in range(num_blocks):
            blk_id = f'blk-{sec_idx:04d}-{blk_idx:02d}'
            nodes.append(NodeRef(blk_id, Level.BLOCK, sec_id))

            num_sents = rng.randint(5, 8)
            blk_sent_ids: list[str] = []
            blk_sent_texts: list[str] = []
            for s_idx in range(num_sents):
                s_id = f'sent-{sec_idx:04d}-{blk_idx:02d}-{s_idx:02d}'
                s_text = _make_sentence(rng, sent_global)
                s_hash = node_hash(s_text)
                sentences.append(
                    SyntheticSentence(
                        sentence_id=s_id,
                        block_id=blk_id,
                        section_id=sec_id,
                        index_in_block=s_idx,
                        text=s_text,
                        content_hash=s_hash,
                    )
                )
                nodes.append(NodeRef(s_id, Level.SENTENCE, blk_id))
                blk_sent_ids.append(s_id)
                blk_sent_texts.append(s_text)
                total_words += len(s_text.split())
                sent_global += 1

            blk_text = ' '.join(blk_sent_texts)
            blocks.append(
                SyntheticBlock(
                    block_id=blk_id,
                    section_id=sec_id,
                    sentence_ids=tuple(blk_sent_ids),
                    text=blk_text,
                    content_hash=node_hash(blk_text),
                )
            )
            if total_words >= target_words:
                break
        sec_idx += 1

    hierarchy = Hierarchy.from_nodes(nodes)
    return SyntheticDocument(
        target_words=target_words,
        seed=seed,
        word_count=total_words,
        section_ids=tuple(section_ids),
        blocks=tuple(blocks),
        sentences=tuple(sentences),
        nodes=tuple(nodes),
        hierarchy=hierarchy,
    )


def mutate_sentence(sentence: str, *, seed: int, edit_step: int) -> str:
    """Return a distinct synthetic replacement sentence."""
    rng = random.Random(seed + (edit_step + 1) * 7919)
    for attempt in range(32):
        candidate = _make_sentence(rng, 100_000 + edit_step * 64 + attempt)
        if candidate != sentence:
            return candidate
    base = sentence[:-1] if sentence.endswith('.') else sentence
    return f'{base} with revision {edit_step + 1}.'


class LinearMoveClassifier:
    """Lightweight deterministic linear classifier head over Level.SENTENCE vectors."""

    def __init__(
        self,
        dims: int,
        *,
        labels: Sequence[str] = _MOVE_LABELS,
        seed: int = 20261215,
        method_ref: str = _CLASSIFIER_METHOD_REF,
    ) -> None:
        _check_positive_int(dims, 'dims')
        if not labels:
            raise ValueError('labels must be non-empty')
        self.dims = dims
        self.labels = tuple(labels)
        self.method_ref = method_ref
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(float(dims))
        self._weights: tuple[tuple[float, ...], ...] = tuple(
            tuple(rng.gauss(0.0, scale) for _ in range(dims))
            for _ in self.labels
        )
        self._bias: tuple[float, ...] = tuple(
            rng.uniform(-0.05, 0.05) for _ in self.labels
        )

    def classify_vector(self, node_id: str, vector: LevelVector) -> Signal:
        if not isinstance(vector, LevelVector):
            raise TypeError(f'vector must be a LevelVector, got {type(vector).__name__}')
        if vector.level is not Level.SENTENCE:
            raise TypeError(
                f'LinearMoveClassifier requires Level.SENTENCE, got {vector.level.name}'
            )
        if len(vector.values) != self.dims:
            raise ValueError(
                f'vector dims {len(vector.values)} != classifier dims {self.dims}'
            )
        vals = vector.values
        logits = [
            math.fsum(w * x for w, x in zip(row, vals)) + b
            for row, b in zip(self._weights, self._bias)
        ]
        max_logit = max(logits)
        exps = [math.exp(v - max_logit) for v in logits]
        denom = math.fsum(exps)
        probs = [e / denom for e in exps]
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        conf = min(1.0, max(0.0, float(probs[best_idx])))
        return Signal(
            node_id=node_id,
            level=Level.SENTENCE.value,
            kind='move',
            value=self.labels[best_idx],
            confidence=conf,
            method_ref=self.method_ref,
            layer='provisional',
            computed_at=datetime.now(timezone.utc).isoformat(),
        )


def _deterministic_unit_vector(dims: int, seed_int: int) -> LevelVector:
    """Fast deterministic unit vector for pre-populating 100k-word LMDB store."""
    # Use a 4-component periodic projection for O(dims) deterministic pre-pop.
    phase = float((seed_int % 997) + 1) * 0.013
    raw = [math.sin(phase * (d + 1) + (seed_int % 31) * 0.17) for d in range(dims)]
    return LevelVector(Level.SENTENCE, l2_normalize(raw))


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError('cannot compute percentile of empty sequence')
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def _summarize_ms(samples_ms: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(x) for x in samples_ms)
    return {
        'p50_ms': _percentile(ordered, 50.0),
        'p95_ms': _percentile(ordered, 95.0),
        'min_ms': ordered[0],
        'mean_ms': float(statistics.fmean(ordered)),
        'max_ms': ordered[-1],
    }


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == 'darwin':
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def _require_sentence_vector(vec: Any) -> LevelVector:
    if not isinstance(vec, LevelVector):
        raise TypeError(f'embedder must return LevelVector, got {type(vec).__name__}')
    if vec.level is not Level.SENTENCE:
        raise TypeError(f'embedder must return Level.SENTENCE, got {vec.level.name}')
    return vec


def _select_edit_indices(sentence_count: int, total_edits: int) -> list[int]:
    if total_edits <= 0:
        return []
    if sentence_count == 1:
        return [0] * total_edits
    if total_edits == 1:
        return [sentence_count // 2]
    return [
        int(round(i * (sentence_count - 1) / (total_edits - 1)))
        for i in range(total_edits)
    ]


def measure_fast_path_latency(
    *,
    target_words: int = 100_000,
    embedder: Any,
    classifier: LinearMoveClassifier,
    lmdb_dir: str | Path,
    warmup_edits: int = 5,
    timed_edits: int = 30,
    seed: int = 20261215,
    model_id: str = 'modernbert-base',
    model_version: str = 'ir04-bench-v1',
    sync_fn: Callable[[], None] | None = None,
    reset_vram_fn: Callable[[], None] | None = None,
    vram_mb_fn: Callable[[], float | None] | None = None,
) -> dict[str, Any]:
    """Measure end-to-end keystroke-to-updated-fast-layer-signal latency."""
    _check_positive_int(target_words, 'target_words')
    _check_non_negative_int(warmup_edits, 'warmup_edits')
    _check_positive_int(timed_edits, 'timed_edits')

    doc = build_synthetic_document(target_words=target_words, seed=seed)
    dims = _check_positive_int(embedder.dims, 'embedder.dims')
    if classifier.dims != dims:
        raise ValueError(f'classifier dims {classifier.dims} != embedder dims {dims}')

    t_pre_0 = time.perf_counter()

    # Pre-populate SegmentationCache for all blocks in the document.
    seg_cache = SegmentationCache(
        segment_sentences,
        max_entries=max(doc.block_count + warmup_edits + timed_edits + 64, 1024),
        key_version=SEGMENTER_ID,
    )
    block_sentences_by_id: dict[str, list[str]] = {}
    sent_by_id = {s.sentence_id: s for s in doc.sentences}
    for blk in doc.blocks:
        seg_cache.get(blk.text)
        block_sentences_by_id[blk.block_id] = [
            sent_by_id[sid].text for sid in blk.sentence_ids
        ]

    # Pre-populate LMDB VectorStore & LayerReconciler for the entire document.
    reconciler = LayerReconciler()
    lmdb_path = Path(lmdb_dir)
    lmdb_path.mkdir(parents=True, exist_ok=True)
    # 512 MiB map size safely holds 100k-word float64 vectors (~30 MiB) + edits.
    store = VectorStore(lmdb_path, map_size=512 * 1024 * 1024)
    try:
        # Use a single pre-populated unit vector per sentence index to exercise
        # real 100k-word LMDB store scale without blocking CPU runs for minutes.
        for idx, sent in enumerate(doc.sentences):
            vec = _deterministic_unit_vector(dims, idx)
            key = VectorKey(
                model_id=model_id,
                model_version=model_version,
                level=Level.SENTENCE,
                content_hash=sent.content_hash,
                dims=dims,
            )
            store.put(key, vec)
            init_sig = classifier.classify_vector(sent.sentence_id, vec)
            reconciler.offer(init_sig, sent.content_hash)

        prepopulate_ms = (time.perf_counter() - t_pre_0) * 1000.0
        lmdb_entries_before = len(store)
        lmdb_size_bytes_before = store.size_bytes()

        # Caller-owned flags map: enable 'move' for this benchmark only (I6 default_flags untouched).
        bench_flags = default_flags()
        move_flag = bench_flags['move']
        bench_flags['move'] = SignalFlag(move_flag.kind, move_flag.gates, enabled=True)
        bench_visibility = VisibilityPolicy.from_rates({'move': 0.05}, gate_passed=True)

        embed_timing_box: list[float] = [0.0]

        def _embed_fn(nodes: tuple[DirtyNode, ...]) -> dict[str, LevelVector]:
            if sync_fn is not None:
                sync_fn()
            t0 = time.perf_counter()
            out: dict[str, LevelVector] = {}
            for node in nodes:
                vec = _require_sentence_vector(embedder.embed_sentence(node.text))
                key = VectorKey(
                    model_id=model_id,
                    model_version=model_version,
                    level=Level.SENTENCE,
                    content_hash=node.resolved_hash(),
                    dims=dims,
                )
                store.put(key, vec)
                out[node.node_id] = vec
            if sync_fn is not None:
                sync_fn()
            t1 = time.perf_counter()
            embed_timing_box[0] = (t1 - t0) * 1000.0
            return out

        def _classify_fn(
            nodes: tuple[DirtyNode, ...],
            embeddings: dict[str, LevelVector],
        ) -> list[Signal]:
            return [
                classifier.classify_vector(node.node_id, embeddings[node.node_id])
                for node in nodes
            ]

        fast_path = FastPath(
            embed_fn=_embed_fn,
            classify_fn=_classify_fn,
            reconciler=reconciler,
            flags=bench_flags,
            visibility=bench_visibility,
        )

        if reset_vram_fn is not None:
            reset_vram_fn()

        total_edits = warmup_edits + timed_edits
        edit_indices = _select_edit_indices(doc.sentence_count, total_edits)

        samples: list[dict[str, Any]] = []
        for step, sent_idx in enumerate(edit_indices):
            target = doc.sentences[sent_idx]
            blk_sents = block_sentences_by_id[target.block_id]
            current_text = blk_sents[target.index_in_block]
            new_text = mutate_sentence(current_text, seed=seed, edit_step=step)
            new_hash = node_hash(new_text)
            blk_sents[target.index_in_block] = new_text
            new_block_text = ' '.join(blk_sents)

            embed_timing_box[0] = 0.0
            if sync_fn is not None:
                sync_fn()
            t_total_0 = time.perf_counter()

            # Stage 1: re-segment edited block (cache miss) + IR-02 ancestor-only dirty_set.
            seg_cache.get(new_block_text)
            dirty = dirty_set(doc.hierarchy, (target.sentence_id,))
            dirty_node = DirtyNode(
                node_id=target.sentence_id,
                text=new_text,
                level=Level.SENTENCE.value,
                section_id=target.section_id,
                content_hash=new_hash,
            )
            t_seg_end = time.perf_counter()

            # Stage 2 & 3: independent 1-sentence embed + LMDB put + classify + reconcile + visibility.
            fp_res = fast_path.on_dirty((dirty_node,))
            if sync_fn is not None:
                sync_fn()
            t_total_1 = time.perf_counter()

            if len(fp_res.emitted) != 1 or len(fp_res.visible) != 1:
                raise RuntimeError(
                    f'expected 1 emitted and 1 visible signal, got '
                    f'{len(fp_res.emitted)} emitted / {len(fp_res.visible)} visible'
                )

            segment_ms = (t_seg_end - t_total_0) * 1000.0
            embed_ms = embed_timing_box[0]
            total_ms = (t_total_1 - t_total_0) * 1000.0
            classify_reconcile_ms = max(0.0, total_ms - segment_ms - embed_ms)
            # Reconcile any tiny clamping difference so stage sum == total_ms.
            total_ms = segment_ms + embed_ms + classify_reconcile_ms

            if step >= warmup_edits:
                samples.append({
                    'edit_step': step - warmup_edits,
                    'sentence_index': sent_idx,
                    'sentence_id': target.sentence_id,
                    'section_id': target.section_id,
                    'segment_ms': segment_ms,
                    'embed_ms': embed_ms,
                    'classify_reconcile_ms': classify_reconcile_ms,
                    'total_ms': total_ms,
                    'emitted_count': len(fp_res.emitted),
                    'visible_count': len(fp_res.visible),
                    'dirty_sentences': len(dirty[Level.SENTENCE]),
                    'dirty_blocks': len(dirty[Level.BLOCK]),
                    'dirty_sections': len(dirty[Level.SECTION]),
                })

        lmdb_entries_after = len(store)
        lmdb_size_bytes_after = store.size_bytes()
    finally:
        store.close()

    latency = {
        'segment_ms': _summarize_ms([s['segment_ms'] for s in samples]),
        'embed_ms': _summarize_ms([s['embed_ms'] for s in samples]),
        'classify_reconcile_ms': _summarize_ms([s['classify_reconcile_ms'] for s in samples]),
        'total_ms': _summarize_ms([s['total_ms'] for s in samples]),
    }

    seg_stats = seg_cache.stats()
    return {
        'warmup_edits': warmup_edits,
        'timed_edits': timed_edits,
        'seed': seed,
        'document': {
            'target_words': doc.target_words,
            'word_count': doc.word_count,
            'section_count': doc.section_count,
            'block_count': doc.block_count,
            'sentence_count': doc.sentence_count,
            'hierarchy_nodes': len(doc.hierarchy),
            'lmdb_entries_before': lmdb_entries_before,
            'lmdb_entries_after': lmdb_entries_after,
            'lmdb_size_bytes_before': lmdb_size_bytes_before,
            'lmdb_size_bytes_after': lmdb_size_bytes_after,
            'segcache_entries': seg_stats.size,
            'segcache_hits': seg_stats.hits,
            'segcache_misses': seg_stats.misses,
            'prepopulate_mode': 'deterministic_unit_vectors',
            'prepopulate_ms': round(prepopulate_ms, 2),
        },
        'latency': latency,
        'under_100ms_p50': latency['total_ms']['p50_ms'] < _BUDGET_MS,
        'under_100ms_p95': latency['total_ms']['p95_ms'] < _BUDGET_MS,
        'resources': {
            'peak_rss_mb': _peak_rss_mb(),
            'peak_vram_mb': vram_mb_fn() if vram_mb_fn is not None else None,
        },
        'samples': samples,
    }


def model_file_sha256s(model_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests of regular files in a local model directory."""
    digests: dict[str, str] = {}
    for entry in sorted(model_dir.iterdir()):
        if not entry.is_file():
            continue
        h = hashlib.sha256()
        with entry.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                h.update(chunk)
        digests[entry.name] = h.hexdigest()
    return digests


class ModernBertSentenceEmbedder:
    """Local ModernBERT-base independent 1-sentence embedder (lazy torch/transformers)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = 'cpu',
        max_length: int = 512,
    ) -> None:
        if device not in ('cpu', 'cuda'):
            raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')

        self._torch = torch
        self.model_dir = Path(model_dir)
        self.device = device
        self.max_length = _check_positive_int(max_length, 'max_length')
        self.precision = 'bfloat16 autocast' if device == 'cuda' else 'float32'

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self._model = AutoModel.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        ).to(device).eval()
        self.dims = int(self._model.config.hidden_size)

    def embed_sentence(self, text: str) -> LevelVector:
        torch = self._torch
        encoded = self._tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        cast_ctx = (
            torch.autocast('cuda', dtype=torch.bfloat16)
            if self.device == 'cuda'
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), cast_ctx:
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state[0].float()
            mask = attention_mask[0].unsqueeze(-1).float()
            denom = mask.sum().clamp(min=1.0)
            pooled = (hidden * mask).sum(dim=0) / denom
            vec = pooled.cpu().tolist()
        return LevelVector(Level.SENTENCE, l2_normalize(vec))

    def sync(self) -> None:
        if self.device == 'cuda':
            self._torch.cuda.synchronize()

    def reset_peak_vram(self) -> None:
        if self.device == 'cuda':
            self._torch.cuda.reset_peak_memory_stats()

    def peak_vram_mb(self) -> float | None:
        if self.device != 'cuda':
            return None
        return round(self._torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)

    def hardware_info(self) -> dict[str, Any]:
        torch = self._torch
        gpu_name = None
        if self.device == 'cuda' and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
        return {
            'platform': platform.platform(),
            'python': platform.python_version(),
            'torch': getattr(torch, '__version__', 'unknown'),
            'gpu_name': gpu_name,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'precision': self.precision,
            'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS'),
            'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
            'mkl_num_threads': os.environ.get('MKL_NUM_THREADS'),
            'torch_num_threads': torch.get_num_threads(),
        }


def _git_toplevel(path: Path) -> Path | None:
    probe = path if path.is_dir() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.exists():
        return None
    proc = subprocess.run(
        ['git', '-C', str(probe), 'rev-parse', '--show-toplevel'],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return Path(proc.stdout.strip()).resolve()


def _is_git_ignored(repo_root: Path, candidate: Path) -> bool:
    rel = candidate.relative_to(repo_root)
    if rel.parts and rel.parts[0] in _IGNORED_TOP_DIRS:
        return True
    proc = subprocess.run(
        ['git', '-C', str(repo_root), 'check-ignore', '-q', str(rel)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def ensure_untracked_output_path(out_path: Path, repo_root: Path | None = None) -> None:
    """Refuse tracked repo paths for raw benchmark JSON output."""
    resolved = Path(out_path).resolve()
    roots: list[Path] = []
    if repo_root is not None:
        roots.append(Path(repo_root).resolve())
    else:
        roots.append(Path(__file__).resolve().parent.parent)
    detected = _git_toplevel(resolved)
    if detected is not None and detected not in roots:
        roots.append(detected)

    for root in roots:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if not _is_git_ignored(root, resolved):
            raise ValueError(
                f'Refusing to write raw benchmark JSON to tracked repo path: {resolved}'
            )


def _fmt(val: float | None, digits: int = 2) -> str:
    if val is None:
        return 'n/a'
    return f'{val:.{digits}f}'


def _fmt_int(val: int | None) -> str:
    if val is None:
        return 'n/a'
    return f'{val:,}'


def _render_stage_table(latency: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    labels = (
        ('segment_ms', '1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`)'),
        ('embed_ms', '2. Embed + LMDB persist (`ModernBERT-base` 1-sent + `VectorStore.put`)'),
        ('classify_reconcile_ms', '3. Classify + Reconcile + Filter (`FastPath` + `LayerReconciler`)'),
        ('total_ms', '**Total (keystroke -> updated fast-layer signal)**'),
    )
    for key, label in labels:
        st = latency[key]
        rows.append(
            f"| {label} | {_fmt(st['p50_ms'])} | {_fmt(st['p95_ms'])} | "
            f"{_fmt(st['min_ms'])} | {_fmt(st['mean_ms'])} | {_fmt(st['max_ms'])} |"
        )
    return rows


def render_report(
    gpu_data: dict[str, Any],
    cpu_data: dict[str, Any],
    *,
    gpu_json_sha256: str | None = None,
    cpu_json_sha256: str | None = None,
) -> str:
    """Render self-contained IR-04 Markdown benchmark report from GPU and CPU JSONs."""
    gpu_hw = gpu_data.get('hardware', {})
    cpu_hw = cpu_data.get('hardware', {})
    model_info = gpu_data.get('model') or cpu_data.get('model') or {}
    digests = model_info.get('file_sha256s', {})
    gpu_doc = gpu_data.get('document', {})
    cpu_doc = cpu_data.get('document', {})
    gpu_res = gpu_data.get('resources', {})
    cpu_res = cpu_data.get('resources', {})

    gpu_device_label = gpu_hw.get('gpu_name') or gpu_data.get('device') or 'cuda'
    gpu_precision = gpu_hw.get('precision', 'n/a')
    cpu_precision = cpu_hw.get('precision', 'n/a')
    cpu_threads = cpu_hw.get('omp_num_threads') or cpu_hw.get('torch_num_threads') or 'n/a'

    gpu_tot = gpu_data['latency']['total_ms']
    cpu_tot = cpu_data['latency']['total_ms']

    lines: list[str] = [
        '# IR-04: 100,000-Word Fast-Path Keystroke Latency Benchmark',
        '',
        '## Basis & Scope',
        '',
        '- **Basis:** synthetic 100,000-word technical report, local ModernBERT-base + synthetic linear head, no corpus text, no G-03/G-04 quality verdict.',
        '- **What was measured:** warm end-to-end keystroke-to-updated-fast-layer-signal latency (`p50` and `p95`) after a single-sentence edit on a pre-populated >= 100,000-word document using the live independent 1-sentence embedding architecture recommended by `IR-03`:',
        '  1. Re-segment the edited paragraph via `service.segcache.SegmentationCache` (`service.segment.segment_sentences`, cache miss on edited block hash) and compute the `IR-02` ancestor-only `dirty_set` on the full document `Hierarchy`.',
        '  2. Independently embed the edited sentence (`LevelVector(Level.SENTENCE, ...)`, invariant I2) with local `ModernBERT-base` (`local_files_only=True`, invariant I9) and persist to the 100k-word LMDB `service.vector_store.VectorStore`.',
        '  3. Run `analysis.fast_path.FastPath.on_dirty` with a deterministic synthetic linear classifier head, update `analysis.reconcile_layers.LayerReconciler`, and filter visible signals via `analysis.visibility.VisibilityPolicy` (using a caller-supplied flag map; default I6 flags remain off).',
        '- **Budget reference:** `docs/todo-02-embedding.md` acceptance criterion — warm recompute after a one-sentence edit returns fast-layer signals in under **100 ms** (`docs/architecture.md` §5.3 / §5.5).',
        '',
        '## Environment, Hardware & Model Digests',
        '',
        '| Field | GPU Run (`cuda`) | CPU Run (`cpu`) |',
        '| --- | --- | --- |',
        f"| Lease ID (`gq`) | `{gpu_data.get('lease_id') or 'n/a'}` | `{cpu_data.get('lease_id') or 'n/a'}` |",
        f"| Raw JSON SHA-256 | `{gpu_json_sha256 or 'n/a'}` | `{cpu_json_sha256 or 'n/a'}` |",
        f"| Device | `{gpu_device_label}` | `CPU` |",
        f"| Precision | `{gpu_precision}` | `{cpu_precision}` |",
        f"| Platform | `{gpu_hw.get('platform', 'n/a')}` | `{cpu_hw.get('platform', 'n/a')}` |",
        f"| Python / PyTorch | `{gpu_hw.get('python', 'n/a')}` / `{gpu_hw.get('torch', 'n/a')}` | `{cpu_hw.get('python', 'n/a')}` / `{cpu_hw.get('torch', 'n/a')}` |",
        f"| Thread caps (BLAS/OMP/MKL) | `{gpu_hw.get('openblas_num_threads')}` / `{gpu_hw.get('omp_num_threads')}` / `{gpu_hw.get('mkl_num_threads')}` | `{cpu_hw.get('openblas_num_threads')}` / `{cpu_hw.get('omp_num_threads')}` / `{cpu_hw.get('mkl_num_threads')}` |",
        f"| Warmup / Timed edits | `{gpu_data.get('warmup_edits')}` / `{gpu_data.get('timed_edits')}` | `{cpu_data.get('warmup_edits')}` / `{cpu_data.get('timed_edits')}` |",
        f"| Seed | `{gpu_data.get('seed')}` | `{cpu_data.get('seed')}` |",
        f"| Peak RSS (MB) | `{_fmt(gpu_res.get('peak_rss_mb'))}` | `{_fmt(cpu_res.get('peak_rss_mb'))}` |",
        f"| Peak PyTorch VRAM (MB) | `{_fmt(gpu_res.get('peak_vram_mb'))}` | `{_fmt(cpu_res.get('peak_vram_mb'))}` |",
        '',
        f"**Model directory:** `{model_info.get('model_dir', 'n/a')}` (dims = `{model_info.get('dims', 'n/a')}`, max_length = `{model_info.get('max_length', 'n/a')}`, classifier = `{model_info.get('classifier_head', 'n/a')}`)",
        '',
        '| Model File | SHA-256 |',
        '| --- | --- |',
    ]
    for fname, digest in sorted(digests.items()):
        lines.append(f'| `{fname}` | `{digest}` |')

    lines.extend([
        '',
        '## Synthetic Document & Store Scale',
        '',
        '| Metric | GPU Run | CPU Run |',
        '| --- | ---: | ---: |',
        f"| Target words | {_fmt_int(gpu_doc.get('target_words'))} | {_fmt_int(cpu_doc.get('target_words'))} |",
        f"| Actual word count | {_fmt_int(gpu_doc.get('word_count'))} | {_fmt_int(cpu_doc.get('word_count'))} |",
        f"| Sections | {_fmt_int(gpu_doc.get('section_count'))} | {_fmt_int(cpu_doc.get('section_count'))} |",
        f"| Paragraphs (blocks) | {_fmt_int(gpu_doc.get('block_count'))} | {_fmt_int(cpu_doc.get('block_count'))} |",
        f"| Sentences | {_fmt_int(gpu_doc.get('sentence_count'))} | {_fmt_int(cpu_doc.get('sentence_count'))} |",
        f"| `Hierarchy` nodes (`IR-02`) | {_fmt_int(gpu_doc.get('hierarchy_nodes'))} | {_fmt_int(cpu_doc.get('hierarchy_nodes'))} |",
        f"| LMDB entries (before / after) | {_fmt_int(gpu_doc.get('lmdb_entries_before'))} / {_fmt_int(gpu_doc.get('lmdb_entries_after'))} | {_fmt_int(cpu_doc.get('lmdb_entries_before'))} / {_fmt_int(cpu_doc.get('lmdb_entries_after'))} |",
        f"| LMDB encoded payload bytes (after) | {_fmt_int(gpu_doc.get('lmdb_size_bytes_after'))} | {_fmt_int(cpu_doc.get('lmdb_size_bytes_after'))} |",
        f"| `SegmentationCache` entries | {_fmt_int(gpu_doc.get('segcache_entries'))} | {_fmt_int(cpu_doc.get('segcache_entries'))} |",
        f"| Pre-populate mode / time (ms) | `{gpu_doc.get('prepopulate_mode', 'n/a')}` / {_fmt(gpu_doc.get('prepopulate_ms'))} | `{cpu_doc.get('prepopulate_mode', 'n/a')}` / {_fmt(cpu_doc.get('prepopulate_ms'))} |",
        '',
        '## Warm Fast-Path Latency Breakdown (1-Sentence Edit on 100k-Word Document)',
        '',
        f'### GPU (`{gpu_device_label}`, `{gpu_precision}`)',
        '',
    ])
    lines.extend(_render_stage_table(gpu_data['latency']))

    lines.extend([
        '',
        f'### CPU (`{cpu_precision}`, {cpu_threads} math threads)',
        '',
    ])
    lines.extend(_render_stage_table(cpu_data['latency']))

    gpu_p50_ok = 'PASS (< 100 ms)' if gpu_data.get('under_100ms_p50') else 'OVER (>= 100 ms)'
    gpu_p95_ok = 'PASS (< 100 ms)' if gpu_data.get('under_100ms_p95') else 'OVER (>= 100 ms)'
    cpu_p50_ok = 'PASS (< 100 ms)' if cpu_data.get('under_100ms_p50') else 'OVER (>= 100 ms)'
    cpu_p95_ok = 'PASS (< 100 ms)' if cpu_data.get('under_100ms_p95') else 'OVER (>= 100 ms)'

    lines.extend([
        '',
        '## Budget Comparison (< 100 ms Warm Fast-Path Target)',
        '',
        '| Tier | Total p50 (ms) | Total p95 (ms) | p50 vs 100 ms | p95 vs 100 ms | Peak RSS (MB) | Peak VRAM (MB) |',
        '| --- | ---: | ---: | :---: | :---: | ---: | ---: |',
        f"| GPU (`{gpu_device_label}`) | {_fmt(gpu_tot['p50_ms'])} | {_fmt(gpu_tot['p95_ms'])} | {gpu_p50_ok} | {gpu_p95_ok} | {_fmt(gpu_res.get('peak_rss_mb'))} | {_fmt(gpu_res.get('peak_vram_mb'))} |",
        f"| CPU (`{cpu_precision}`, {cpu_threads} threads) | {_fmt(cpu_tot['p50_ms'])} | {_fmt(cpu_tot['p95_ms'])} | {cpu_p50_ok} | {cpu_p95_ok} | {_fmt(cpu_res.get('peak_rss_mb'))} | n/a |",
        '',
        '## Residuals & Open Items',
        '',
        '- This benchmark uses synthetic 100,000-word technical-report prose with local `ModernBERT-base` and a synthetic deterministic linear classifier head; it is **not** a G-03 or G-04 quality verdict and does not read private corpus documents or stored labels.',
        '- Initial LMDB store pre-population uses deterministic unit vectors of identical dimension (`dims`) to establish realistic 100,000-word LMDB, `SegmentationCache`, `Hierarchy`, and `LayerReconciler` state; every warmup and timed edit runs the real encoder, LMDB `put`, classifier head, reconciler, and visibility filter.',
        '- Editor IPC / UI rendering overhead and any G-03 model / G-04 trained classifier head differences remain untested until wired into the live editor.',
        '- `IR-04` remains `partial` until the G-03 selected model and G-04 trained fast-layer classifier head are wired in the live editor.',
        '',
    ])
    return '\n'.join(lines)


def _cmd_bench(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    ensure_untracked_output_path(out_path)
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f'model directory not found: {model_dir}')

    embedder = ModernBertSentenceEmbedder(
        model_dir,
        device=args.device,
        max_length=args.max_length,
    )
    classifier = LinearMoveClassifier(dims=embedder.dims, seed=args.seed)

    with tempfile.TemporaryDirectory(prefix='ir04_lmdb_') as tmp_dir:
        measurements = measure_fast_path_latency(
            target_words=args.target_words,
            embedder=embedder,
            classifier=classifier,
            lmdb_dir=Path(tmp_dir) / 'vectors.lmdb',
            warmup_edits=args.warmup,
            timed_edits=args.edits,
            seed=args.seed,
            sync_fn=embedder.sync,
            reset_vram_fn=embedder.reset_peak_vram,
            vram_mb_fn=embedder.peak_vram_mb,
        )

    payload = {
        'schema_version': 1,
        'device': args.device,
        'lease_id': args.lease_id or os.environ.get('GQ_LEASE_ID'),
        'hardware': embedder.hardware_info(),
        'model': {
            'model_dir': str(model_dir),
            'max_length': args.max_length,
            'dims': embedder.dims,
            'classifier_head': classifier.method_ref,
            'file_sha256s': model_file_sha256s(model_dir),
        },
        **measurements,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    gpu_path = Path(args.gpu)
    cpu_path = Path(args.cpu)
    gpu_bytes = gpu_path.read_bytes()
    cpu_bytes = cpu_path.read_bytes()
    gpu_data = json.loads(gpu_bytes.decode('utf-8'))
    cpu_data = json.loads(cpu_bytes.decode('utf-8'))
    if args.gpu_lease_id:
        gpu_data['lease_id'] = args.gpu_lease_id
    if args.cpu_lease_id:
        cpu_data['lease_id'] = args.cpu_lease_id
    report_md = render_report(
        gpu_data,
        cpu_data,
        gpu_json_sha256=hashlib.sha256(gpu_bytes).hexdigest(),
        cpu_json_sha256=hashlib.sha256(cpu_bytes).hexdigest(),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_md, encoding='utf-8')
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m experiments.bench_fast_path_100k',
        description='IR-04 100,000-word fast-path keystroke latency benchmark.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_bench = sub.add_parser('bench', help='Run 100k-word fast-path latency benchmark.')
    p_bench.add_argument('--device', choices=('cuda', 'cpu'), required=True)
    p_bench.add_argument('--model-dir', required=True)
    p_bench.add_argument('--out', required=True)
    p_bench.add_argument('--target-words', type=int, default=100_000)
    p_bench.add_argument('--warmup', type=int, default=5)
    p_bench.add_argument('--edits', type=int, default=30)
    p_bench.add_argument('--seed', type=int, default=20261215)
    p_bench.add_argument('--max-length', type=int, default=512)
    p_bench.add_argument('--lease-id', default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_report = sub.add_parser('report', help='Render Markdown report from GPU & CPU JSONs.')
    p_report.add_argument('--gpu', required=True)
    p_report.add_argument('--cpu', required=True)
    p_report.add_argument('--out', required=True)
    p_report.add_argument('--gpu-lease-id', default=None)
    p_report.add_argument('--cpu-lease-id', default=None)
    p_report.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
