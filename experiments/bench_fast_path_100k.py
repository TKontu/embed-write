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
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import http.client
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
from service.vectors import CrossLevelError, Level, LevelVector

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
DEFAULT_BGE_M3_MODEL_ID = 'BAAI/bge-m3'
DEFAULT_BGE_M3_REVISION = '5617a9f61b028005a4858fdac845db406aefb181'
DEFAULT_BGE_M3_MODEL_DIR = (
    Path.home()
    / '.cache'
    / 'huggingface'
    / 'hub'
    / 'models--BAAI--bge-m3'
    / 'snapshots'
    / DEFAULT_BGE_M3_REVISION
)
DEFAULT_MV135P_BUNDLE_DIR = Path('/work/embed-write/output/moves/mv135p-r313/bundle')
DEFAULT_DISTILLED_ONNX_PATH = Path('/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx')
DEFAULT_HF_MODEL_DIR = Path('/work/embed-write/output/hf-rhetorical-moves-v1')
DEFAULT_PUBLIC_OOD_SECTIONS_JSONL = Path('/work/embed-write/output/public-ood-eval/sections.jsonl')
DEFAULT_PUBLIC_OOD_TABLE_JSONL = Path('/work/embed-write/output/moves/mv134-r313/table-public.jsonl')
_REDUNDANCY_BLOCK_SIZE = 512
_BASELINE_BUNDLE_P50_MS = 59.91
_BASELINE_BUNDLE_P95_MS = 68.00
_BASELINE_BUNDLE_VRAM_MB = 3691.37
_A830_BASELINE_P50_MS = 74.42
_A830_BASELINE_P95_MS = 92.23
_A830_BASELINE_VRAM_MB = 2978.24
_I8_FORBIDDEN_KEYS = frozenset({
    'quality',
    'quality_score',
    'overall_score',
    'aggregate_score',
    'coherence_score',
    'grade',
    'rating',
    'score',
})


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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_onnx_classifier(
    onnx_path: str | Path = DEFAULT_DISTILLED_ONNX_PATH,
    *,
    intra_op_num_threads: int = 1,
) -> tuple[Any, float, str]:
    """Lazily load an offline CPU OnnxClassifier (I9) and return (clf, load_s, sha256)."""
    _check_positive_int(intra_op_num_threads, 'onnx_threads')
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f'ONNX classifier file not found: {path}')
    sha256 = _file_sha256(path)
    from analysis.onnx_export import OnnxClassifier

    t0 = time.perf_counter()
    clf = OnnxClassifier.load(path, intra_op_num_threads=intra_op_num_threads)
    load_seconds = round(time.perf_counter() - t0, 4)
    return clf, load_seconds, sha256


def make_onnx_fast_path_classifier(
    classifier: Any,
    *,
    method_ref: str = 'pt05-onnx-distilled',
) -> Callable[[tuple[DirtyNode, ...], dict[str, LevelVector]], tuple[Signal, ...]]:
    """Wrap an OnnxClassifier into a FastPath classify_fn upholding I2, I4, I8."""
    def _classify_fn(
        nodes: tuple[DirtyNode, ...],
        embeddings: dict[str, LevelVector],
    ) -> tuple[Signal, ...]:
        signals: list[Signal] = []
        now = datetime.now(timezone.utc).isoformat()
        for node in nodes:
            if node.level != Level.SENTENCE.value:
                raise CrossLevelError(
                    f'ONNX fast-path classifier requires sentence level (I2); got {node.level!r}'
                )
            vec = embeddings[node.node_id]
            if not isinstance(vec, LevelVector):
                raise TypeError(f'expected LevelVector, got {type(vec).__name__}')
            if vec.level is not Level.SENTENCE:
                raise CrossLevelError(
                    f'ONNX fast-path classifier requires Level.SENTENCE (I2); got {vec.level.name}'
                )
            label, prob, _ = classifier.predict_one(vec, level=Level.SENTENCE)
            conf = min(1.0, max(0.0, float(prob)))
            signals.append(
                Signal(
                    node_id=node.node_id,
                    level=Level.SENTENCE.value,
                    kind='move',
                    value=str(label),
                    confidence=conf,
                    method_ref=method_ref,
                    layer='provisional',
                    computed_at=now,
                )
            )
        return tuple(signals)

    return _classify_fn


def measure_redundancy_scale(
    units: Sequence[Any],
    *,
    warmup: int = 3,
    runs: int = 10,
    threshold: float = 0.85,
    limit: int | None = 50,
) -> dict[str, Any]:
    """Benchmark vectorized RD-01 redundant_pairs over Level.SENTENCE units (I2)."""
    _check_non_negative_int(warmup, 'redundancy_warmup')
    _check_positive_int(runs, 'redundancy_runs')
    from analysis.redundancy import Unit, redundant_pairs

    unit_list = list(units)
    for unit in unit_list:
        if not isinstance(unit, Unit):
            raise TypeError(f'expected Unit, got {type(unit).__name__}')
        if unit.vector.level is not Level.SENTENCE:
            raise CrossLevelError(
                f'RD-01 scale benchmark requires Level.SENTENCE units (I2); got {unit.vector.level.name}'
            )

    n_units = len(unit_list)
    n_sections = len({u.section_id for u in unit_list})
    dims = len(unit_list[0].vector.values) if unit_list else 0
    n_blocks_512 = math.ceil(n_units / _REDUNDANCY_BLOCK_SIZE) if n_units > 0 else 0

    for _ in range(warmup):
        redundant_pairs(unit_list, threshold=threshold, limit=limit)

    samples_ms: list[float] = []
    pairs_found = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        pairs = redundant_pairs(unit_list, threshold=threshold, limit=limit)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
        pairs_found = len(pairs)

    return {
        'n_units': n_units,
        'n_sections': n_sections,
        'dims': dims,
        'n_blocks_512': n_blocks_512,
        'threshold': float(threshold),
        'limit': limit,
        'pairs_found': pairs_found,
        **_summarize_ms(samples_ms),
    }


def measure_fast_path_latency(
    *,
    target_words: int = 100_000,
    embedder: Any,
    classifier: LinearMoveClassifier | None = None,
    classify_fn: Callable[[tuple[DirtyNode, ...], dict[str, LevelVector]], Sequence[Signal]] | None = None,
    modernbert_scorer: Any | None = None,
    lmdb_dir: str | Path,
    warmup_edits: int = 5,
    timed_edits: int = 30,
    seed: int = 20261215,
    model_id: str = 'modernbert-base',
    model_version: str = 'ir04-bench-v1',
    sync_fn: Callable[[], None] | None = None,
    reset_vram_fn: Callable[[], None] | None = None,
    vram_mb_fn: Callable[[], float | None] | None = None,
    with_redundancy: bool = False,
    redundancy_warmup: int = 3,
    redundancy_runs: int = 10,
    redundancy_threshold: float = 0.85,
    redundancy_limit: int = 50,
) -> dict[str, Any]:
    """Measure end-to-end keystroke-to-updated-fast-layer-signal latency."""
    _check_positive_int(target_words, 'target_words')
    _check_non_negative_int(warmup_edits, 'warmup_edits')
    _check_positive_int(timed_edits, 'timed_edits')
    if classifier is None and classify_fn is None and modernbert_scorer is None:
        raise ValueError('either classifier, classify_fn, or modernbert_scorer must be provided')
    if classify_fn is not None and not callable(classify_fn):
        raise TypeError('classify_fn must be callable')

    from analysis.modernbert_fast_path import CachedEmbedder, SectionNode

    active_embedder = embedder
    cached_embedder: CachedEmbedder | None = None
    if isinstance(embedder, CachedEmbedder):
        cached_embedder = embedder
    elif modernbert_scorer is not None:
        cached_embedder = CachedEmbedder(embedder, model_id=model_id, max_entries=16_384)
        active_embedder = cached_embedder

    doc = build_synthetic_document(target_words=target_words, seed=seed)
    dims = _check_positive_int(active_embedder.dims, 'embedder.dims')
    if classifier is not None and classifier.dims != dims:
        raise ValueError(f'classifier dims {classifier.dims} != embedder dims {dims}')

    t_pre_0 = time.perf_counter()

    # Pre-populate SegmentationCache for all blocks in the document.
    seg_cache = SegmentationCache(
        segment_sentences,
        max_entries=max(doc.block_count + warmup_edits + timed_edits + 64, 1024),
        key_version=SEGMENTER_ID,
    )
    block_sentences_by_id: dict[str, list[str]] = {}
    section_nodes_by_id: dict[str, list[SectionNode]] = {}
    sent_idx_in_section: dict[str, int] = {}
    sent_by_id = {s.sentence_id: s for s in doc.sentences}
    for blk in doc.blocks:
        seg_cache.get(blk.text)
        block_sentences_by_id[blk.block_id] = [
            sent_by_id[sid].text for sid in blk.sentence_ids
        ]
        sec_list = section_nodes_by_id.setdefault(blk.section_id, [])
        for sid in blk.sentence_ids:
            s_obj = sent_by_id[sid]
            sent_idx_in_section[sid] = len(sec_list)
            sec_list.append(
                SectionNode(
                    node_id=s_obj.sentence_id,
                    text=s_obj.text,
                    content_hash=s_obj.content_hash,
                    paragraph_id=s_obj.block_id,
                    level=Level.SENTENCE.value,
                )
            )

    # Pre-populate LMDB VectorStore & LayerReconciler for the entire document.
    reconciler = LayerReconciler()
    lmdb_path = Path(lmdb_dir)
    lmdb_path.mkdir(parents=True, exist_ok=True)
    # 512 MiB map size safely holds 100k-word float64 vectors (~30-40 MiB) + edits.
    store = VectorStore(lmdb_path, map_size=512 * 1024 * 1024)
    init_ts = datetime.now(timezone.utc).isoformat()
    redundancy_units: list[Any] | None = [] if with_redundancy else None
    unit_cls: Any = None
    if with_redundancy:
        from analysis.redundancy import Unit as _RedundancyUnit

        unit_cls = _RedundancyUnit
    try:
        # Use a single pre-populated unit vector per sentence index to exercise
        # real 100k-word LMDB store scale without blocking CPU runs for minutes.
        for idx, sent in enumerate(doc.sentences):
            vec = _deterministic_unit_vector(dims, idx)
            if redundancy_units is not None:
                redundancy_units.append(unit_cls(sent.sentence_id, sent.section_id, idx, vec))
            key = VectorKey(
                model_id=model_id,
                model_version=model_version,
                level=Level.SENTENCE,
                content_hash=sent.content_hash,
                dims=dims,
            )
            store.put(key, vec)
            if classifier is not None:
                init_sig = classifier.classify_vector(sent.sentence_id, vec)
            else:
                init_sig = Signal(
                    node_id=sent.sentence_id,
                    level=Level.SENTENCE.value,
                    kind='move',
                    value='other',
                    confidence=0.5,
                    method_ref='ir04-prepopulate-init',
                    layer='provisional',
                    computed_at=init_ts,
                )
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
        modernbert_timing_box: list[float] = [0.0]

        def _embed_fn(nodes: tuple[DirtyNode, ...]) -> dict[str, LevelVector]:
            if sync_fn is not None:
                sync_fn()
            t0 = time.perf_counter()
            out: dict[str, LevelVector] = {}
            for node in nodes:
                if cached_embedder is not None:
                    vec = _require_sentence_vector(
                        cached_embedder.embed_sentence(node.text, content_hash=node.resolved_hash())
                    )
                else:
                    vec = _require_sentence_vector(active_embedder.embed_sentence(node.text))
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

        if modernbert_scorer is not None:
            def _section_provider(sec_id: str) -> tuple[str, Sequence[SectionNode]]:
                return f'Section {sec_id}', section_nodes_by_id.get(sec_id, ())

            base_mb_classify_fn = modernbert_scorer.make_classify_fn(
                section_provider=_section_provider,
                method_ref=f'modernbert-hf:{modernbert_scorer.model_version}',
                live=True,
            )

            def resolved_classify_fn(
                nodes: tuple[DirtyNode, ...],
                embeddings: dict[str, LevelVector],
            ) -> Sequence[Signal]:
                if sync_fn is not None:
                    sync_fn()
                t_mb_0 = time.perf_counter()
                sigs = base_mb_classify_fn(nodes, embeddings)
                if sync_fn is not None:
                    sync_fn()
                modernbert_timing_box[0] = (time.perf_counter() - t_mb_0) * 1000.0
                return sigs
        elif classify_fn is not None:
            resolved_classify_fn = classify_fn
        else:
            assert classifier is not None

            def resolved_classify_fn(
                nodes: tuple[DirtyNode, ...],
                embeddings: dict[str, LevelVector],
            ) -> list[Signal]:
                return [
                    classifier.classify_vector(node.node_id, embeddings[node.node_id])
                    for node in nodes
                ]

        fast_path = FastPath(
            embed_fn=_embed_fn,
            classify_fn=resolved_classify_fn,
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
            sec_nodes = section_nodes_by_id[target.section_id]
            sec_nodes[sent_idx_in_section[target.sentence_id]] = SectionNode(
                node_id=target.sentence_id,
                text=new_text,
                content_hash=new_hash,
                paragraph_id=target.block_id,
                level=Level.SENTENCE.value,
            )

            embed_timing_box[0] = 0.0
            modernbert_timing_box[0] = 0.0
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

            cache_hit_ms: float | None = None
            if modernbert_scorer is not None:
                t_hit_0 = time.perf_counter()
                _ = modernbert_scorer.score_section(
                    target.section_id,
                    sec_nodes,
                    section_heading=f'Section {target.section_id}',
                    live=True,
                )
                cache_hit_ms = (time.perf_counter() - t_hit_0) * 1000.0

            segment_ms = (t_seg_end - t_total_0) * 1000.0
            embed_ms = embed_timing_box[0]
            total_ms = (t_total_1 - t_total_0) * 1000.0
            classify_reconcile_ms = max(0.0, total_ms - segment_ms - embed_ms)
            # Reconcile any tiny clamping difference so stage sum == total_ms.
            total_ms = segment_ms + embed_ms + classify_reconcile_ms

            if step >= warmup_edits:
                sample_row: dict[str, Any] = {
                    'edit_step': step - warmup_edits,
                    'sentence_index': sent_idx,
                    'sentence_id': target.sentence_id,
                    'section_id': target.section_id,
                    'segment_ms': segment_ms,
                    'embed_ms': embed_ms,
                    'embed_lmdb_ms': embed_ms,
                    'classify_reconcile_ms': classify_reconcile_ms,
                    'total_ms': total_ms,
                    'emitted_count': len(fp_res.emitted),
                    'visible_count': len(fp_res.visible),
                    'dirty_sentences': len(dirty[Level.SENTENCE]),
                    'dirty_blocks': len(dirty[Level.BLOCK]),
                    'dirty_sections': len(dirty[Level.SECTION]),
                }
                if modernbert_scorer is not None:
                    sample_row['modernbert_dirty_ms'] = modernbert_timing_box[0]
                    sample_row['cache_hit_ms'] = cache_hit_ms
                samples.append(sample_row)

        lmdb_entries_after = len(store)
        lmdb_size_bytes_after = store.size_bytes()
    finally:
        store.close()

    embed_summary = _summarize_ms([s['embed_lmdb_ms'] for s in samples])
    latency = {
        'segment_ms': _summarize_ms([s['segment_ms'] for s in samples]),
        'embed_ms': embed_summary,
        'embed_lmdb_ms': dict(embed_summary),
        'classify_reconcile_ms': _summarize_ms([s['classify_reconcile_ms'] for s in samples]),
        'total_ms': _summarize_ms([s['total_ms'] for s in samples]),
    }

    under_100ms_p50 = latency['total_ms']['p50_ms'] < _BUDGET_MS
    under_100ms_p95 = latency['total_ms']['p95_ms'] < _BUDGET_MS
    seg_stats = seg_cache.stats()
    result: dict[str, Any] = {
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
        'under_100ms_p50': under_100ms_p50,
        'under_100ms_p95': under_100ms_p95,
        'passes_100ms_target': bool(under_100ms_p50 and under_100ms_p95),
        'resources': {
            'peak_rss_mb': _peak_rss_mb(),
            'peak_vram_mb': vram_mb_fn() if vram_mb_fn is not None else None,
        },
        'samples': samples,
    }
    if modernbert_scorer is not None:
        result['modernbert_dirty_ms'] = _summarize_ms([s['modernbert_dirty_ms'] for s in samples])
        result['modernbert_cache_hit_ms'] = _summarize_ms([s['cache_hit_ms'] for s in samples])
        result['modernbert_cache_stats'] = asdict(modernbert_scorer.cache_stats())
    if cached_embedder is not None:
        result['embed_cache_stats'] = asdict(cached_embedder.stats())
    if redundancy_units is not None:
        result['redundancy_100k'] = measure_redundancy_scale(
            redundancy_units,
            warmup=redundancy_warmup,
            runs=redundancy_runs,
            threshold=redundancy_threshold,
            limit=redundancy_limit,
        )
        result['resources']['peak_rss_mb'] = _peak_rss_mb()
    return result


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
        t_load_0 = time.perf_counter()
        self._model = AutoModel.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        ).to(device).eval()
        if device == 'cuda':
            torch.cuda.synchronize()
        self.model_load_seconds = round(time.perf_counter() - t_load_0, 4)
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


class BgeM3SentenceEmbedder:
    """Local BAAI/bge-m3 independent 1-sentence [CLS] embedder (lazy torch/transformers)."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_BGE_M3_MODEL_DIR,
        *,
        device: str = 'cuda',
        max_length: int = 512,
        precision: str | None = None,
    ) -> None:
        if device not in ('cpu', 'cuda'):
            raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
        resolved_precision = precision or ('bf16' if device == 'cuda' else 'fp32')
        if resolved_precision not in ('bf16', 'fp32'):
            raise ValueError(f'precision must be "bf16" or "fp32", got {resolved_precision!r}')
        if device == 'cpu' and resolved_precision != 'fp32':
            raise ValueError('CPU execution supports precision="fp32" only')

        # Enforce I9 offline execution before importing transformers.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['USE_HUB_KERNELS'] = 'NO'

        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')

        self._torch = torch
        self.model_dir = Path(model_dir).expanduser()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f'local BAAI/bge-m3 model directory not found: {self.model_dir}')
        self.device = device
        self.max_length = _check_positive_int(max_length, 'max_length')
        self._use_bf16 = device == 'cuda' and resolved_precision == 'bf16'
        self.precision = 'bfloat16 autocast' if self._use_bf16 else 'float32'

        if device == 'cuda':
            torch.cuda.init()
            torch.cuda.synchronize()
        t_load_0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self._model = AutoModel.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        ).to(device).eval()
        if device == 'cuda':
            torch.cuda.synchronize()
        self.model_load_seconds = round(time.perf_counter() - t_load_0, 4)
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
            if self._use_bf16
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), cast_ctx:
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            cls_vec = outputs.last_hidden_state[0, 0].float()
            vec = cls_vec.cpu().tolist()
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


class BundleFastPathScorer:
    """Local mv135-production-bundle/1 scorer adapted via make_bundle_fast_path_classifier."""

    def __init__(
        self,
        bundle_dir: str | Path = DEFAULT_MV135P_BUNDLE_DIR,
        *,
        device: str = 'cuda',
        precision: str | None = None,
        apply_d191_overrides: bool = True,
    ) -> None:
        if device not in ('cpu', 'cuda'):
            raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
        resolved_precision = precision or ('bf16' if device == 'cuda' else 'fp32')
        if resolved_precision not in ('bf16', 'fp32'):
            raise ValueError(f'precision must be "bf16" or "fp32", got {resolved_precision!r}')
        if device == 'cpu' and resolved_precision != 'fp32':
            raise ValueError('CPU execution supports precision="fp32" only')

        from analysis.bundle_fast_path import load_bundle_metadata

        self.metadata = load_bundle_metadata(
            bundle_dir,
            apply_d191_overrides=apply_d191_overrides,
        )
        bdir = self.metadata.bundle_dir
        weights_path = bdir / 'model.safetensors'
        if not weights_path.is_file():
            raise FileNotFoundError(f'missing model.safetensors in {bdir}')

        # Enforce I9 offline execution before importing transformers.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['USE_HUB_KERNELS'] = 'NO'

        import tokenizers
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel

        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')

        self._torch = torch
        self.device = device
        self._use_bf16 = device == 'cuda' and resolved_precision == 'bf16'
        self.precision = 'bfloat16 autocast' if self._use_bf16 else 'float32'
        self._max_tokens = int(self.metadata.input_config.get('max_tokens', 2048))
        attention = str(self.metadata.encoder.get('attention', 'sdpa'))

        if device == 'cuda':
            torch.cuda.init()
            torch.cuda.synchronize()
        t_load_0 = time.perf_counter()

        config = AutoConfig.from_pretrained(bdir, local_files_only=True)
        encoder = AutoModel.from_config(config, dtype=torch.float32, attn_implementation=attention)
        head_classes: dict[str, int] = {
            'role': len(self.metadata.role_classes),
            **{m: 2 for m in self.metadata.marks},
        }

        class _MultiHeadTagger(torch.nn.Module):
            def __init__(self, enc: Any, dropout: float) -> None:
                super().__init__()
                self.encoder = enc
                self.drop = torch.nn.Dropout(dropout)
                self.heads = torch.nn.ModuleDict(
                    {
                        h: torch.nn.Linear(enc.config.hidden_size, n_cls)
                        for h, n_cls in head_classes.items()
                    }
                )

            def forward(
                self,
                ids: Any,
                marks: Any,
                use_bf16: bool,
            ) -> dict[str, Any]:
                cast = (
                    torch.autocast('cuda', dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with cast:
                    states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
                pooled = self.drop(states[marks].float())
                return {h: layer(pooled) for h, layer in self.heads.items()}

        net = _MultiHeadTagger(encoder, self.metadata.dropout)
        state = load_file(str(weights_path), device='cpu')
        net.load_state_dict(state, strict=True)
        del state
        self._net = net.to(device).eval()
        self._tok = tokenizers.Tokenizer.from_file(str(bdir / 'tokenizer.json'))
        self._cls_id = int(getattr(config, 'cls_token_id', 50281))
        self._sep_id = int(getattr(config, 'sep_token_id', 50282))

        if device == 'cuda':
            torch.cuda.synchronize()
        self.model_load_seconds = round(time.perf_counter() - t_load_0, 4)

    def score_texts(self, texts: list[str]) -> dict[str, Any]:
        torch = self._torch
        ids_list: list[int] = [self._cls_id]
        marks_list: list[int] = []
        for sent in texts:
            s_ids = self._tok.encode(sent, add_special_tokens=False).ids
            remaining = self._max_tokens - len(ids_list) - 1
            if remaining <= 0:
                raise ValueError(f'input exceeds bundle max_tokens={self._max_tokens}')
            if len(s_ids) > remaining:
                s_ids = s_ids[:remaining]
            ids_list.extend(s_ids)
            ids_list.append(self._sep_id)
            marks_list.append(len(ids_list) - 1)

        ids_t = torch.tensor(ids_list, dtype=torch.long, device=self.device)
        marks_t = torch.tensor(marks_list, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out_map = self._net(ids_t, marks_t, self._use_bf16)
            role_np = out_map['role'].detach().cpu().numpy()
            marks_np = {
                m: out_map[m].detach().cpu().numpy()
                for m in self.metadata.marks
                if m in out_map
            }
        return {'role': role_np, 'marks': marks_np}

    def make_classify_fn(
        self,
        *,
        method_ref: str = 'mv135p-r313-bundle',
    ) -> Callable[[tuple[DirtyNode, ...], Any], tuple[Signal, ...]]:
        from analysis.bundle_fast_path import make_bundle_fast_path_classifier

        return make_bundle_fast_path_classifier(
            self.score_texts,
            metadata=self.metadata,
            method_ref=method_ref,
        )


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


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
    *,
    mode: int | None = None,
) -> None:
    """Atomically write a JSON file via a sibling .part file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n'
    with part.open('w', encoding='utf-8') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    if mode is not None:
        os.chmod(part, mode)
    os.replace(part, path)


def _fmt(val: float | None, digits: int = 2) -> str:
    if val is None:
        return 'n/a'
    return f'{val:.{digits}f}'


def _fmt_int(val: int | None) -> str:
    if val is None:
        return 'n/a'
    return f'{val:,}'


def _render_stage_table(
    latency: dict[str, dict[str, float]],
    *,
    embed_label: str = '2. Embed + LMDB persist (`ModernBERT-base` 1-sent + `VectorStore.put`)',
    classify_label: str = '3. Classify + Reconcile + Filter (`FastPath` + `LayerReconciler`)',
) -> list[str]:
    rows = [
        '| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    embed_key = 'embed_lmdb_ms' if 'embed_lmdb_ms' in latency else 'embed_ms'
    labels = (
        ('segment_ms', '1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`)'),
        (embed_key, embed_label),
        ('classify_reconcile_ms', classify_label),
        ('total_ms', '**Total (keystroke -> updated fast-layer signal)**'),
    )
    for key, label in labels:
        st = latency[key]
        rows.append(
            f"| {label} | {_fmt(st['p50_ms'])} | {_fmt(st['p95_ms'])} | "
            f"{_fmt(st['min_ms'])} | {_fmt(st['mean_ms'])} | {_fmt(st['max_ms'])} |"
        )
    return rows


def render_production_stack_section(
    prod_data: dict[str, Any],
    *,
    json_sha256: str | None = None,
) -> str:
    """Render the G-03 (BAAI/bge-m3) + MV-135p (ModernBERT-large bundle) IR-04 section."""
    hw = prod_data.get('hardware', {})
    model_info = prod_data.get('model', {})
    load_s = prod_data.get('model_load_seconds', {})
    doc = prod_data.get('document', {})
    res = prod_data.get('resources', {})
    latency = prod_data['latency']
    tot = latency['total_ms']

    device_label = hw.get('gpu_name') or prod_data.get('device') or 'cuda'
    precision = hw.get('precision', 'n/a')
    embedder_name = model_info.get('embedder', DEFAULT_BGE_M3_MODEL_ID)
    classifier_name = model_info.get('classifier', 'mv135p-r313-bundle')
    overrides = model_info.get('d191_overrides') or {}
    overrides_str = (
        ', '.join(f'`{k}={v}`' for k, v in sorted(overrides.items()))
        if overrides
        else 'none'
    )
    p50_ok = 'PASS (< 100 ms)' if prod_data.get('under_100ms_p50') else 'OVER (>= 100 ms)'
    p95_ok = 'PASS (< 100 ms)' if prod_data.get('under_100ms_p95') else 'OVER (>= 100 ms)'
    target_ok = 'PASS (< 100 ms)' if prod_data.get('passes_100ms_target') else 'OVER (>= 100 ms)'

    lines: list[str] = [
        '## Production Fast Stack (`G-03` `BAAI/bge-m3` + `MV-135p` `ModernBERT-large` Serve Bundle)',
        '',
        '- **Basis:** synthetic 100,000-word technical report (`seed=20261215`, identical document to baseline), local `BAAI/bge-m3` (`1024`-dim `[CLS]` L2-normalized independent sentence embeddings, `D-193` / `G-03` passed) + local `mv135p-r313` `ModernBERT-large` serve bundle (`analysis.bundle_fast_path.make_bundle_fast_path_classifier`, `D-191` Option A override), zero private corpus text, not a gate pass, default signal flags remain off per invariant I6.',
        '',
        '### Environment, Models & Combined Resource Usage',
        '',
        '| Field | Value |',
        '| --- | --- |',
        f"| Lease ID (`gq`) | `{prod_data.get('lease_id') or 'n/a'}` |",
        f"| Raw JSON SHA-256 | `{json_sha256 or 'n/a'}` |",
        f"| Device / Precision | `{device_label}` / `{precision}` |",
        f"| Platform | `{hw.get('platform', 'n/a')}` |",
        f"| Python / PyTorch | `{hw.get('python', 'n/a')}` / `{hw.get('torch', 'n/a')}` |",
        f"| Thread caps (BLAS/OMP/MKL) | `{hw.get('openblas_num_threads')}` / `{hw.get('omp_num_threads')}` / `{hw.get('mkl_num_threads')}` |",
        f"| Warmup / Timed edits | `{prod_data.get('warmup_edits')}` / `{prod_data.get('timed_edits')}` |",
        f"| Embedder | `{embedder_name}` (pooling=`{model_info.get('embedder_pooling', 'cls')}`, dims=`{model_info.get('dims', 'n/a')}`, max_length=`{model_info.get('max_length', 'n/a')}`) |",
        f"| Fast classifier | `{classifier_name}` (`bundle_sha256={model_info.get('bundle_sha256', 'n/a')}`) |",
        f"| Calibration / D-191 overrides | `T_role={_fmt(model_info.get('role_temperature'), 4)}`, `tau_role={_fmt(model_info.get('role_accept_tau'), 4)}`, overrides: {overrides_str} |",
        f"| Model load time (embedder / classifier / total) | `{_fmt(load_s.get('embedder'))} s` / `{_fmt(load_s.get('classifier'))} s` / `{_fmt(load_s.get('total'))} s` |",
        f"| Combined Peak PyTorch VRAM (MB) | `{_fmt(res.get('peak_vram_mb'))}` |",
        f"| Peak RSS (MB) | `{_fmt(res.get('peak_rss_mb'))}` |",
        f"| Document / LMDB scale | `{_fmt_int(doc.get('word_count'))}` words, `{_fmt_int(doc.get('sentence_count'))}` sentences, LMDB `{_fmt_int(doc.get('lmdb_entries_before'))}` -> `{_fmt_int(doc.get('lmdb_entries_after'))}` (`{_fmt_int(doc.get('lmdb_size_bytes_after'))}` bytes) |",
        '',
        f'### Stage Breakdown (`{device_label}`, `{precision}`)',
        '',
    ]
    lines.extend(
        _render_stage_table(
            latency,
            embed_label=f'2. Embed + LMDB persist (`{embedder_name}` 1-sent `[CLS]` + `VectorStore.put`)',
            classify_label=f'3. Classify + Reconcile + Filter (`{classifier_name}` via `make_bundle_fast_path_classifier` + `LayerReconciler`)',
        )
    )
    lines.extend([
        '',
        '### Production Stack vs < 100 ms Target',
        '',
        '| Stack | Total p50 (ms) | Total p95 (ms) | Total max (ms) | p50 vs 100 ms | p95 vs 100 ms | Target (`passes_100ms_target`) | Combined Peak VRAM (MB) |',
        '| --- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |',
        f"| `BAAI/bge-m3` + `mv135p` bundle (`{device_label}`, `{precision}`) | {_fmt(tot['p50_ms'])} | {_fmt(tot['p95_ms'])} | {_fmt(tot['max_ms'])} | {p50_ok} | {p95_ok} | {target_ok} | {_fmt(res.get('peak_vram_mb'))} |",
        '',
    ])
    return '\n'.join(lines)


def render_distilled_stack_section(
    data: dict[str, Any],
    *,
    json_sha256: str | None = None,
    baseline_bundle_p50_ms: float = _BASELINE_BUNDLE_P50_MS,
    baseline_bundle_p95_ms: float = _BASELINE_BUNDLE_P95_MS,
    baseline_bundle_vram_mb: float = _BASELINE_BUNDLE_VRAM_MB,
) -> str:
    """Render the distilled ONNX fast-stack + multi-block RD-01 100k-word section."""
    hw = data.get('hardware', {})
    model_info = data.get('model', {})
    load_s = data.get('model_load_seconds', {})
    doc = data.get('document', {})
    res = data.get('resources', {})
    latency = data['latency']
    tot = latency['total_ms']
    rd = data.get('redundancy_100k')

    device_label = hw.get('gpu_name') or data.get('device') or 'cuda'
    precision = hw.get('precision', 'n/a')
    embedder_name = model_info.get('embedder', DEFAULT_BGE_M3_MODEL_ID)
    onnx_path = str(model_info.get('onnx_path', DEFAULT_DISTILLED_ONNX_PATH))
    onnx_name = Path(onnx_path).name
    onnx_sha = model_info.get('onnx_sha256', 'n/a')
    onnx_threads = model_info.get('onnx_threads', 1)
    model_type = model_info.get('model_type', 'n/a')
    calibration = model_info.get('calibration') or 'none'
    labels = model_info.get('labels') or []
    labels_str = ', '.join(str(lbl) for lbl in labels) if labels else 'n/a'

    file_shas = model_info.get('file_sha256s') or {}
    primary_embedder_file = next(
        (k for k in ('pytorch_model.bin', 'model.safetensors', 'config.json') if k in file_shas),
        next(iter(sorted(file_shas)), None),
    )
    embedder_sha_str = (
        f'`{primary_embedder_file}={file_shas[primary_embedder_file]}`'
        if primary_embedder_file is not None
        else '`n/a`'
    )

    p50_ok = 'PASS (< 100 ms)' if data.get('under_100ms_p50') else 'OVER (>= 100 ms)'
    p95_ok = 'PASS (< 100 ms)' if data.get('under_100ms_p95') else 'OVER (>= 100 ms)'
    target_ok = 'PASS (< 100 ms)' if data.get('passes_100ms_target') else 'OVER (>= 100 ms)'

    p50_val = float(tot['p50_ms'])
    p95_val = float(tot['p95_ms'])
    vram_val = res.get('peak_vram_mb')
    p50_speedup = baseline_bundle_p50_ms / p50_val if p50_val > 0 else 0.0
    p95_speedup = baseline_bundle_p95_ms / p95_val if p95_val > 0 else 0.0
    p50_delta = p50_val - baseline_bundle_p50_ms
    p95_delta = p95_val - baseline_bundle_p95_ms
    if vram_val is not None and baseline_bundle_vram_mb > 0:
        vram_saved_mb = baseline_bundle_vram_mb - float(vram_val)
        vram_saved_pct = (vram_saved_mb / baseline_bundle_vram_mb) * 100.0
        vram_delta_str = f'-{_fmt(vram_saved_mb)} MB (-{_fmt(vram_saved_pct, 1)}%)'
    else:
        vram_delta_str = 'n/a'

    word_count_str = _fmt_int(doc.get('word_count'))
    seed_val = data.get('seed', 20261215)

    lines: list[str] = [
        f'## Distilled ONNX Fast Stack (`G-03` `{embedder_name}` + `DS-03`/`PT-05` `{onnx_name}`) & 100k-Word `RD-01` Scale',
        '',
        f'- **Basis:** synthetic {word_count_str}-word technical report (`seed={seed_val}`, zero private corpus text), LLM-built provisional distilled ONNX head (`{onnx_name}`, `expert_count=0`, `$0.00` USD), not a gate verdict, default signal flags remain off per invariant I6.',
        '',
        '### Environment, Models & Resource Usage',
        '',
        '| Field | Value |',
        '| --- | --- |',
        f"| Lease ID (`gq`) | `{data.get('lease_id') or 'n/a'}` |",
        f"| Raw JSON SHA-256 | `{json_sha256 or 'n/a'}` |",
        f"| Device / Precision | `{device_label}` / `{precision}` |",
        f"| Platform | `{hw.get('platform', 'n/a')}` |",
        f"| Python / PyTorch | `{hw.get('python', 'n/a')}` / `{hw.get('torch', 'n/a')}` |",
        f"| Thread caps (BLAS/OMP/MKL) | `{hw.get('openblas_num_threads')}` / `{hw.get('omp_num_threads')}` / `{hw.get('mkl_num_threads')}` |",
        f"| Warmup / Timed edits | `{data.get('warmup_edits')}` / `{data.get('timed_edits')}` |",
        f"| Embedder | `{embedder_name}` (pooling=`{model_info.get('embedder_pooling', 'cls')}`, dims=`{model_info.get('dims', 'n/a')}`, max_length=`{model_info.get('max_length', 'n/a')}`, {embedder_sha_str}) |",
        f"| Distilled ONNX classifier | `{onnx_name}` (type=`{model_type}`, CPU `intra_op_num_threads={onnx_threads}`, calibration=`{calibration}`, labels=`{labels_str}`) |",
        f"| ONNX SHA-256 | `{onnx_sha}` |",
        f"| Model load time (embedder / classifier / total) | `{_fmt(load_s.get('embedder'))} s` / `{_fmt(load_s.get('classifier'), 4)} s` / `{_fmt(load_s.get('total'))} s` |",
        f"| Peak PyTorch VRAM (MB) | `{_fmt(vram_val)}` |",
        f"| Peak RSS (MB) | `{_fmt(res.get('peak_rss_mb'))}` |",
        f"| Document / LMDB scale | `{word_count_str}` words, `{_fmt_int(doc.get('sentence_count'))}` sentences, `{_fmt_int(doc.get('section_count'))}` sections, LMDB `{_fmt_int(doc.get('lmdb_entries_before'))}` -> `{_fmt_int(doc.get('lmdb_entries_after'))}` (`{_fmt_int(doc.get('lmdb_size_bytes_after'))}` bytes) |",
        '',
        f'### Stage Breakdown (`{device_label}`, `{precision}` + CPU ONNX `{onnx_threads}`-thread)',
        '',
    ]
    lines.extend(
        _render_stage_table(
            latency,
            embed_label=f'2. Embed + LMDB persist (`{embedder_name}` 1-sent `[CLS]` + `VectorStore.put`)',
            classify_label=f'3. Classify + Reconcile + Filter (`{onnx_name}` CPU ONNX `{onnx_threads}`-thread + `LayerReconciler`)',
        )
    )
    lines.extend([
        '',
        '### Side-by-Side Comparison vs Prior `bge-m3 + mv135p` Bundle (< 100 ms Target)',
        '',
        '| Stack | Total p50 (ms) | Total p95 (ms) | p50 vs 100 ms | p95 vs 100 ms | Target (`passes_100ms_target`) | Peak VRAM (MB) |',
        '| --- | ---: | ---: | :---: | :---: | :---: | ---: |',
        f"| Prior `BAAI/bge-m3` + `mv135p` bundle (`ModernBERT-large` GPU) | {_fmt(baseline_bundle_p50_ms)} | {_fmt(baseline_bundle_p95_ms)} | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | {_fmt(baseline_bundle_vram_mb)} |",
        f"| Distilled `{embedder_name}` + `{onnx_name}` (CPU ONNX `{onnx_threads}`-thread) | {_fmt(p50_val)} | {_fmt(p95_val)} | {p50_ok} | {p95_ok} | {target_ok} | {_fmt(vram_val)} |",
        '',
        f'- **Delta vs `bge-m3 + mv135p` bundle:** `p50` `{p50_delta:+.2f} ms` (`{p50_speedup:.2f}x`), `p95` `{p95_delta:+.2f} ms` (`{p95_speedup:.2f}x`), Peak VRAM `{vram_delta_str}`.',
        '',
    ])

    if isinstance(rd, dict):
        lines.extend([
            f"### 100k-Word Vectorized `RD-01` Scale (`{_fmt_int(rd.get('n_units'))}` Sentences, `{rd.get('n_blocks_512')}` 512-Row Blocks)",
            '',
            '| Units (`Level.SENTENCE`) | Sections | Dims | 512-Row Blocks | Threshold / Limit | Pairs Found | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |',
            '| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            (
                f"| {_fmt_int(rd.get('n_units'))} | {_fmt_int(rd.get('n_sections'))} | "
                f"{_fmt_int(rd.get('dims'))} | {rd.get('n_blocks_512')} | "
                f"`{rd.get('threshold')}` / `{rd.get('limit')}` | {_fmt_int(rd.get('pairs_found'))} | "
                f"{_fmt(rd.get('p50_ms'))} | {_fmt(rd.get('p95_ms'))} | "
                f"{_fmt(rd.get('min_ms'))} | {_fmt(rd.get('mean_ms'))} | {_fmt(rd.get('max_ms'))} |"
            ),
            '',
        ])

    return '\n'.join(lines)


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


def _select_strided_public_ood_sections(
    sections_jsonl: Path,
    *,
    n_sections: int = 60,
    table_jsonl: Path | None = DEFAULT_PUBLIC_OOD_TABLE_JSONL,
) -> list[dict[str, Any]]:
    """Deterministically select ``n_sections`` public OOD sections (3:1 arXiv/Gutenberg).

    When ``table_jsonl`` is present, intersects with the 259 matched public OOD sections
    so the 60-section slice matches the ``R313/A828`` benchmark exactly.
    """
    allowed_keys: set[tuple[str, str]] | None = None
    if table_jsonl is not None and table_jsonl.is_file():
        allowed_keys = set()
        with table_jsonl.open('r', encoding='utf-8') as tfh:
            for line in tfh:
                line = line.strip()
                if not line:
                    continue
                trow = json.loads(line)
                dk = trow.get('doc') or trow.get('doc_id')
                sk = trow.get('section') or trow.get('section_id')
                if dk and sk:
                    allowed_keys.add((str(dk), str(sk)))

    arxiv_rows: list[dict[str, Any]] = []
    gutenberg_rows: list[dict[str, Any]] = []
    other_rows: list[dict[str, Any]] = []
    with sections_jsonl.open('r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get('paragraphs'):
                continue
            if allowed_keys is not None and (str(row.get('doc', '')), str(row.get('section', ''))) not in allowed_keys:
                continue
            doc_id = str(row.get('doc', ''))
            if doc_id.startswith('arxiv'):
                arxiv_rows.append(row)
            elif doc_id.startswith('gutenberg'):
                gutenberg_rows.append(row)
            else:
                other_rows.append(row)

    def _stride(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if k <= 0 or not rows:
            return []
        if len(rows) <= k:
            return list(rows)
        return [rows[int(round(i * (len(rows) - 1) / (k - 1)))] for i in range(k)]

    if arxiv_rows and gutenberg_rows:
        n_gutenberg = min(len(gutenberg_rows), max(1, n_sections // 4))
        n_arxiv = min(len(arxiv_rows), n_sections - n_gutenberg)
        return _stride(arxiv_rows, n_arxiv) + _stride(gutenberg_rows, n_gutenberg)
    return _stride(arxiv_rows + gutenberg_rows + other_rows, n_sections)


def run_public_ood_parity_check(
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    *,
    sections_jsonl: str | Path = DEFAULT_PUBLIC_OOD_SECTIONS_JSONL,
    n_sections: int = 60,
    device: str = 'cuda',
    operating_point: str = 'strict_5pct',
    compile_model: bool = False,
    compile_mode: str = 'default',
) -> dict[str, Any]:
    """Verify 100.0% role/mark parity against ``AutoModel.from_pretrained(...).predict()``
    at matching dtype (``max_prob_abs_diff <= 1e-5``) and ``bf16`` vs ``fp32``
    ``top1_role_parity >= 0.995`` on ``n_sections`` public OOD sections.
    """
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['USE_HUB_KERNELS'] = 'NO'

    import torch
    from transformers import AutoModel, AutoTokenizer

    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    hf_dir = Path(hf_model_dir).expanduser().resolve()
    sec_path = Path(sections_jsonl).expanduser().resolve()
    if not hf_dir.is_dir():
        raise FileNotFoundError(f'HF model dir not found: {hf_dir}')
    if not sec_path.is_file():
        raise FileNotFoundError(f'public OOD sections.jsonl not found: {sec_path}')

    selected = _select_strided_public_ood_sections(sec_path, n_sections=n_sections)
    if not selected:
        raise ValueError(f'no non-empty sections found in {sec_path}')

    # Verify D-191 default floor on a metadata load (no extra weights needed)
    from analysis.modernbert_fast_path import load_modernbert_metadata

    d191_meta = load_modernbert_metadata(
        hf_dir, operating_point=operating_point, apply_d191_overrides=True
    )
    d191_soc_floor_ok = d191_meta.mark_thresholds.get('states_own_conclusion', 0.0) >= 0.50

    # Scorer under test (bf16, apply_d191_overrides=False for exact parity with AutoModel.predict)
    scorer_bf16 = ModernBertFastPathScorer(
        hf_dir,
        device=device,
        precision='bf16' if device == 'cuda' else 'fp32',
        operating_point=operating_point,
        apply_d191_overrides=False,
        warmup_passes=2,
        compile_model=compile_model,
        compile_mode=compile_mode,
    )

    tok = AutoTokenizer.from_pretrained(
        str(hf_dir),
        local_files_only=True,
        trust_remote_code=True,
    )
    ref_bf16 = AutoModel.from_pretrained(
        str(hf_dir),
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation='sdpa',
    ).to(device=device, dtype=(torch.bfloat16 if device == 'cuda' else torch.float32)).eval()

    total_sents = 0
    bf16_role_matches = 0
    bf16_accepted_matches = 0
    bf16_mark_total = 0
    bf16_mark_matches = 0
    max_role_prob_diff = 0.0
    max_mark_prob_diff = 0.0

    # Prepare section inputs (identical sentences/paragraphs for scorer and reference)
    prepared: list[tuple[str, str, list[list[str]], list[SectionNode]]] = []
    for s_idx, row in enumerate(selected):
        sec_id = f"{row.get('doc', 'doc')}::{row.get('section', f'sec-{s_idx}')}"
        heading = str(row.get('heading') or '')
        paras_sents: list[list[str]] = []
        sec_nodes: list[SectionNode] = []
        sent_counter = 0
        for p_i, para in enumerate(row.get('paragraphs') or []):
            p_text = str(para.get('text') or '').strip() if isinstance(para, dict) else str(para).strip()
            if not p_text:
                continue
            sents = [s.strip() for s in segment_sentences(p_text) if s.strip()]
            if not sents:
                continue
            paras_sents.append(sents)
            for s_text in sents:
                sec_nodes.append(
                    SectionNode(
                        node_id=f's_{sent_counter}',
                        text=s_text,
                        paragraph_id=f'p_{p_i}',
                    )
                )
                sent_counter += 1
        if paras_sents:
            prepared.append((sec_id, heading, paras_sents, sec_nodes))

    bf16_scorer_labels: list[str] = []
    bf16_cast_ctx = (
        torch.autocast('cuda', dtype=torch.bfloat16)
        if device == 'cuda'
        else contextlib.nullcontext()
    )
    for sec_id, heading, paras_sents, sec_nodes in prepared:
        scorer_preds = scorer_bf16.score_section(
            sec_id, sec_nodes, section_heading=heading, live=False
        )
        with bf16_cast_ctx:
            ref_preds = ref_bf16.predict(
                paras_sents,
                tokenizer=tok,
                heading=heading or None,
                operating_point=operating_point,
            )
        if len(scorer_preds) != len(ref_preds):
            raise RuntimeError(
                f'span count mismatch in {sec_id}: scorer={len(scorer_preds)} vs ref={len(ref_preds)}'
            )
        for node, ref_item in zip(sec_nodes, ref_preds, strict=True):
            sp = scorer_preds[node.node_id]
            total_sents += 1
            bf16_scorer_labels.append(sp.role_label)
            if sp.role_label == ref_item['role']['label']:
                bf16_role_matches += 1
            if sp.role_accepted == ref_item['role']['accepted']:
                bf16_accepted_matches += 1
            for cls, p_val in sp.role_probs.items():
                ref_p = float(ref_item['role']['probabilities'][cls])
                diff = abs(round(p_val, 6) - ref_p)
                if diff > max_role_prob_diff:
                    max_role_prob_diff = diff
            for m_name, m_dict in sp.marks.items():
                bf16_mark_total += 1
                ref_m = ref_item['marks'][m_name]
                if bool(m_dict['positive']) == bool(ref_m['active']):
                    bf16_mark_matches += 1
                m_diff = abs(round(float(m_dict['p']), 6) - float(ref_m['probability']))
                if m_diff > max_mark_prob_diff:
                    max_mark_prob_diff = m_diff

    del ref_bf16
    if device == 'cuda':
        torch.cuda.empty_cache()

    # Now compare bf16 scorer top-1 role predictions against fp32 AutoModel.predict
    ref_fp32 = AutoModel.from_pretrained(
        str(hf_dir),
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation='sdpa',
    ).to(device=device, dtype=torch.float32).eval()

    fp32_matches = 0
    cursor = 0
    for sec_id, heading, paras_sents, sec_nodes in prepared:
        ref_preds_fp32 = ref_fp32.predict(
            paras_sents,
            tokenizer=tok,
            heading=heading or None,
            operating_point=operating_point,
        )
        for ref_item in ref_preds_fp32:
            if bf16_scorer_labels[cursor] == ref_item['role']['label']:
                fp32_matches += 1
            cursor += 1
    del ref_fp32
    if device == 'cuda':
        torch.cuda.empty_cache()

    role_parity = bf16_role_matches / max(1, total_sents)
    accepted_parity = bf16_accepted_matches / max(1, total_sents)
    mark_parity = bf16_mark_matches / max(1, bf16_mark_total)
    bf16_vs_fp32_parity = fp32_matches / max(1, total_sents)

    passes = bool(
        role_parity == 1.0
        and accepted_parity == 1.0
        and mark_parity == 1.0
        and max_role_prob_diff <= 1e-5
        and max_mark_prob_diff <= 1e-5
        and bf16_vs_fp32_parity >= 0.995
        and d191_soc_floor_ok
    )
    scorer_stats = scorer_bf16.stats()
    return {
        'schema': 'd206-modernbert-fast-path-parity/1',
        'basis': 'LLM-built / public-OOD provisional',
        'expert_count': 0,
        'usd_cost': 0.0,
        'lease_id': os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE'),
        'hf_model_dir': str(hf_dir),
        'operating_point': operating_point,
        'compile_model': bool(scorer_stats['compile_model']),
        'compile_mode': str(scorer_stats['compile_mode']),
        'compiled': bool(scorer_stats['compiled']),
        'compile_fallback_reason': scorer_stats['compile_fallback_reason'],
        'compile_buckets': list(scorer_stats['compile_buckets']),
        'compile_warmup_seconds': float(scorer_stats['compile_warmup_seconds']),
        'n_sections': len(prepared),
        'n_sentences': total_sents,
        'bf16_role_parity': round(role_parity, 6),
        'bf16_role_accepted_parity': round(accepted_parity, 6),
        'bf16_mark_parity': round(mark_parity, 6),
        'bf16_max_role_prob_diff': float(max_role_prob_diff),
        'bf16_max_mark_prob_diff': float(max_mark_prob_diff),
        'bf16_vs_fp32_top1_role_parity': round(bf16_vs_fp32_parity, 6),
        'd191_soc_floor_ok': d191_soc_floor_ok,
        'passes_parity_gates': passes,
    }


def render_modernbert_hf_section(
    bench_data: dict[str, Any],
    *,
    parity_data: dict[str, Any] | None = None,
    json_sha256: str | None = None,
    parity_json_sha256: str | None = None,
) -> str:
    """Render the ModernBERT-large HF GPU fast-path + two-tier LRU cache section for IR-04."""
    hw = bench_data.get('hardware', {})
    model_info = bench_data.get('model', {})
    load_s = bench_data.get('model_load_seconds', {})
    doc = bench_data.get('document', {})
    res = bench_data.get('resources', {})
    latency = bench_data['latency']
    tot = latency['total_ms']
    mb_dirty = bench_data.get('modernbert_dirty_ms', {})
    mb_hit = bench_data.get('modernbert_cache_hit_ms', {})
    mb_cache = bench_data.get('modernbert_cache_stats', {})
    emb_cache = bench_data.get('embed_cache_stats', {})

    device_label = hw.get('gpu_name') or bench_data.get('device') or 'cuda'
    precision = hw.get('precision', 'n/a')
    p50_ok = 'PASS (< 100 ms)' if bench_data.get('under_100ms_p50') else 'OVER (>= 100 ms)'
    p95_ok = 'PASS (< 100 ms)' if bench_data.get('under_100ms_p95') else 'OVER (>= 100 ms)'

    lines: list[str] = [
        '## ModernBERT-large HF GPU Fast-Path & Two-Tier LRU Cache (`D-206` Wave 1 `R313/A830`)',
        '',
        '- **Basis & Provenance:** `LLM-built / public-OOD & synthetic scale provisional`, `expert_count = 0`, `$0.00` USD cloud spend. Synthetic 100,013-word technical report (`seed=20261215`, zero private corpus text) plus 60 open-license public OOD sections (`45` arXiv + `15` Project Gutenberg). Default signal flags remain OFF per invariant I6; `ModernBertFastPathScorer` and `CachedEmbedder` are unwired in product code by design (wired in Wave 2 `R313/A833`).',
        '',
        '### Environment, Models & Co-Resident Resource Usage',
        '',
        '| Field | Value |',
        '| --- | --- |',
        f"| Lease ID (`gq`) | `{bench_data.get('lease_id') or 'n/a'}` |",
        f"| Raw Bench JSON SHA-256 | `{json_sha256 or 'n/a'}` |",
        f"| Device / Precision | `{device_label}` / `{precision}` |",
        f"| Platform | `{hw.get('platform', 'n/a')}` |",
        f"| Python / PyTorch | `{hw.get('python', 'n/a')}` / `{hw.get('torch', 'n/a')}` |",
        f"| Thread caps (`D-081` BLAS/OMP/MKL) | `{hw.get('openblas_num_threads')}` / `{hw.get('omp_num_threads')}` / `{hw.get('mkl_num_threads')}` |",
        f"| Warmup / Timed edits | `{bench_data.get('warmup_edits')}` / `{bench_data.get('timed_edits')}` |",
        f"| Embedder | `{model_info.get('embedder', DEFAULT_BGE_M3_MODEL_ID)}` (`CachedEmbedder`, `max_entries={emb_cache.get('max_entries', 16384)}`, hits=`{emb_cache.get('hits', 'n/a')}`, misses=`{emb_cache.get('misses', 'n/a')}`) |",
        f"| Fast classifier | `ModernBertFastPathScorer` (`model_version={model_info.get('model_version', 'n/a')}`, `operating_point={model_info.get('operating_point', 'strict_5pct')}`, `role_accept_tau={_fmt(model_info.get('role_accept_tau'), 4)}`, `max_live_tokens={model_info.get('max_live_tokens', 1024)}`) |",
        f"| Model load time (embedder / classifier / total) | `{_fmt(load_s.get('embedder'))} s` / `{_fmt(load_s.get('classifier'))} s` / `{_fmt(load_s.get('total'))} s` |",
        f"| Co-resident Peak PyTorch VRAM (MB) | `{_fmt(res.get('peak_vram_mb'))}` (target `<= 4,200 MB`) |",
        f"| Peak RSS (MB) | `{_fmt(res.get('peak_rss_mb'))}` |",
        f"| Document / LMDB scale | `{_fmt_int(doc.get('word_count'))}` words, `{_fmt_int(doc.get('sentence_count'))}` sentences, `{_fmt_int(doc.get('section_count'))}` sections |",
        '',
        f'### 100k-Word Keystroke Stage Breakdown (`{device_label}`, `bf16` + SDPA, `max_live_tokens={model_info.get("max_live_tokens", 1024)}`)',
        '',
    ]
    lines.extend(
        _render_stage_table(
            latency,
            embed_label=f"2. Embed + LMDB persist (`{model_info.get('embedder', DEFAULT_BGE_M3_MODEL_ID)}` via `CachedEmbedder` + `VectorStore.put`)",
            classify_label='3. Classify + Reconcile + Filter (`ModernBertFastPathScorer` dirty-section `bf16` + `LayerReconciler`)',
        )
    )
    lines.extend([
        '',
        '### Dirty-Section vs Cache-Hit Latency (`ModernBertFastPathScorer`)',
        '',
        '| Operation | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) | Target |',
        '| --- | ---: | ---: | ---: | ---: | ---: | :---: |',
        f"| Dirty-section `ModernBERT-large` `bf16` (`L <= {model_info.get('max_live_tokens', 1024)}`) | {_fmt(mb_dirty.get('p50_ms'))} | {_fmt(mb_dirty.get('p95_ms'))} | {_fmt(mb_dirty.get('min_ms'))} | {_fmt(mb_dirty.get('mean_ms'))} | {_fmt(mb_dirty.get('max_ms'))} | `<= 25 ms` p50 / `<= 35 ms` p95 |",
        f"| Unchanged-section LRU cache hit (`max_sections={mb_cache.get('max_sections', 512)}`) | {_fmt(mb_hit.get('p50_ms'), 4)} | {_fmt(mb_hit.get('p95_ms'), 4)} | {_fmt(mb_hit.get('min_ms'), 4)} | {_fmt(mb_hit.get('mean_ms'), 4)} | {_fmt(mb_hit.get('max_ms'), 4)} | `<= 0.2 ms` |",
        f"| Warm 1-paragraph edit E2E (total) | {_fmt(tot['p50_ms'])} | {_fmt(tot['p95_ms'])} | {_fmt(tot['min_ms'])} | {_fmt(tot['mean_ms'])} | {_fmt(tot['max_ms'])} | {p50_ok} / {p95_ok} |",
        '',
    ])

    if parity_data is not None:
        role_pct = float(parity_data.get('bf16_role_parity', 0.0)) * 100.0
        mark_pct = float(parity_data.get('bf16_mark_parity', 0.0)) * 100.0
        fp32_pct = float(parity_data.get('bf16_vs_fp32_top1_role_parity', 0.0)) * 100.0
        lines.extend([
            f"### 60-Section Public OOD Parity Verification (`{parity_data.get('n_sections', 60)}` Sections, `{_fmt_int(parity_data.get('n_sentences'))}` Sentences)",
            '',
            '| Check | Observed | Target | Verdict |',
            '| --- | ---: | :---: | :---: |',
            f"| Role parity vs `AutoModel.predict()` (`bf16` matching dtype) | `{role_pct:.2f}%` | `100.00%` | {'PASS' if role_pct == 100.0 else 'FAIL'} |",
            f"| Mark parity vs `AutoModel.predict()` (`bf16` matching dtype, 8 marks) | `{mark_pct:.2f}%` | `100.00%` | {'PASS' if mark_pct == 100.0 else 'FAIL'} |",
            f"| Max prob abs diff (`role` / `mark`) | `{parity_data.get('bf16_max_role_prob_diff', 0.0):.2e}` / `{parity_data.get('bf16_max_mark_prob_diff', 0.0):.2e}` | `<= 1e-5` | {'PASS' if max(float(parity_data.get('bf16_max_role_prob_diff', 1.0)), float(parity_data.get('bf16_max_mark_prob_diff', 1.0))) <= 1e-5 else 'FAIL'} |",
            f"| `bf16` vs `fp32` top-1 role parity | `{fp32_pct:.2f}%` | `>= 99.50%` | {'PASS' if fp32_pct >= 99.5 else 'FAIL'} |",
            '',
        ])
        if parity_json_sha256:
            lines.append(f'- Parity lease ID: `{parity_data.get("lease_id") or "n/a"}`, raw parity JSON SHA-256: `{parity_json_sha256}`.')
            lines.append('')

    return '\n'.join(lines)


def _http_get_json(
    host: str,
    port: int,
    path: str,
    *,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    if host != '127.0.0.1':
        raise ValueError(f'loopback-only invariant I9 violated: host={host!r}')
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request('GET', path)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode('utf-8')) if raw else {}
        return resp.status, data
    finally:
        conn.close()


def _http_post_batch(
    host: str,
    port: int,
    items: Sequence[Mapping[str, Any]],
    *,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    if host != '127.0.0.1':
        raise ValueError(f'loopback-only invariant I9 violated: host={host!r}')
    body = json.dumps({'items': list(items)}).encode('utf-8')
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            'POST',
            '/v1/batch',
            body=body,
            headers={
                'Content-Type': 'application/json',
                'Content-Length': str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode('utf-8')) if raw else {}
        return resp.status, data
    finally:
        conn.close()


def _has_forbidden_i8_keys(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).strip().lower() in _I8_FORBIDDEN_KEYS:
                return True
            if _has_forbidden_i8_keys(v):
                return True
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            if _has_forbidden_i8_keys(elem):
                return True
    return False


def _validate_live_http_signals(
    payload: Mapping[str, Any],
    expected_ids: Sequence[str],
    *,
    allow_move: bool = False,
) -> tuple[int, bool, bool, bool, bool]:
    """Validate /v1/batch response against I2, I4, I6, and I8."""
    from analysis.signals import BANNED_WORDS

    results = payload.get('results')
    if not isinstance(results, list) or len(results) != len(expected_ids):
        raise RuntimeError(
            f'invalid /v1/batch results length: expected {len(expected_ids)}, '
            f'got {len(results) if isinstance(results, list) else type(results).__name__}'
        )
    i2_ok = True
    i4_ok = True
    i6_ok = True
    i8_ok = not _has_forbidden_i8_keys(payload)
    signal_count = 0
    for entry in results:
        if not isinstance(entry, Mapping):
            raise RuntimeError(f'invalid /v1/batch result entry: {entry!r}')
        inner = entry.get('result') if isinstance(entry.get('result'), Mapping) else entry
        sigs = inner.get('signals')
        if not isinstance(sigs, list):
            raise RuntimeError(f'invalid signals list in entry: {entry!r}')
        for sig in sigs:
            signal_count += 1
            if not isinstance(sig, Mapping):
                i4_ok = False
                continue
            if sig.get('level') != Level.SENTENCE.value:
                i2_ok = False
            conf = sig.get('confidence')
            if (
                isinstance(conf, bool)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
                or not (0.0 <= float(conf) <= 1.0)
            ):
                i4_ok = False
            method_ref = sig.get('method_ref')
            if not isinstance(method_ref, str) or not method_ref.strip():
                i4_ok = False
            if sig.get('layer') != 'provisional':
                i4_ok = False
            kind = sig.get('kind')
            if not isinstance(kind, str) or not kind.strip():
                i4_ok = False
            if not allow_move and kind == 'move':
                i6_ok = False
            for text_field in (str(kind or ''), str(method_ref or '')):
                low = text_field.lower()
                if any(bw in low for bw in BANNED_WORDS):
                    i8_ok = False
    return signal_count, i2_ok, i4_ok, i6_ok, i8_ok


def _latest_tracker_sample(handler: Any, operation: str = 'batch_total') -> float | None:
    tracker = getattr(handler, '_latency_tracker', None)
    if tracker is None:
        return None
    lock = getattr(tracker, '_lock', None)
    samples_map = getattr(tracker, '_samples', None)
    if lock is None or not isinstance(samples_map, Mapping):
        return None
    with lock:
        window = samples_map.get(operation)
        if not window:
            return None
        return float(window[-1])


def measure_live_http_latency(
    *,
    target_words: int = 100_000,
    warmup_edits: int = 5,
    timed_edits: int = 30,
    seed: int = 20261215,
    service_factory: Callable[[], tuple[Any, Any]] | None = None,
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = 'cuda',
    max_live_tokens: int = 1024,
    operating_point: str = 'strict_5pct',
    embedder: str = 'bge-m3',
    enable_marks: bool = True,
    sync_fn: Callable[[], None] | None = None,
    reset_vram_fn: Callable[[], None] | None = None,
    vram_mb_fn: Callable[[], float | None] | None = None,
    on_server_started: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Measure warm 1-sentence edit latency over loopback HTTP POST /v1/batch."""
    _check_positive_int(target_words, 'target_words')
    _check_non_negative_int(warmup_edits, 'warmup_edits')
    _check_positive_int(timed_edits, 'timed_edits')

    doc = build_synthetic_document(target_words=target_words, seed=seed)

    # Pre-populate SegmentationCache & per-section sentence tables for dirty-section dispatch.
    seg_cache = SegmentationCache(
        segment_sentences,
        max_entries=max(doc.block_count + warmup_edits + timed_edits + 64, 1024),
        key_version=SEGMENTER_ID,
    )
    block_sentences_by_id: dict[str, list[str]] = {}
    section_sentences_by_id: dict[str, list[list[str]]] = {}
    sent_idx_in_section: dict[str, int] = {}
    sent_by_id = {s.sentence_id: s for s in doc.sentences}
    for blk in doc.blocks:
        seg_cache.get(blk.text)
        block_sentences_by_id[blk.block_id] = [
            sent_by_id[sid].text for sid in blk.sentence_ids
        ]
        sec_list = section_sentences_by_id.setdefault(blk.section_id, [])
        for sid in blk.sentence_ids:
            s_obj = sent_by_id[sid]
            sent_idx_in_section[sid] = len(sec_list)
            sec_list.append([s_obj.sentence_id, s_obj.text, s_obj.content_hash])

    max_section_sents = max((len(v) for v in section_sentences_by_id.values()), default=1)

    t_build_0 = time.perf_counter()
    if service_factory is not None:
        service, handler = service_factory()
    else:
        from service.live_analysis_server import build_live_analysis_service

        hf_dir = Path(hf_model_dir).expanduser()
        if not hf_dir.is_dir():
            raise FileNotFoundError(f'HF model directory not found: {hf_dir}')
        service, handler = build_live_analysis_service(
            fast_classifier='modernbert-hf',
            hf_model_dir=hf_dir,
            max_live_tokens=max_live_tokens,
            operating_point=operating_point,
            embedder=embedder,
            device=device,
            host='127.0.0.1',
            port=0,
            enforce_gates=True,
            enable_marks=enable_marks,
            max_batch=max(256, max_section_sents + 16),
        )
    service_build_seconds = round(time.perf_counter() - t_build_0, 4)

    def _section_items(sec_id: str) -> list[dict[str, str]]:
        heading = f'Section {sec_id}'
        return [
            {
                'id': row[0],
                'section_id': sec_id,
                'section_heading': heading,
                'text': row[1],
                'hash': row[2],
            }
            for row in section_sentences_by_id[sec_id]
        ]

    total_edits = warmup_edits + timed_edits
    edit_indices = _select_edit_indices(doc.sentence_count, total_edits)

    samples: list[dict[str, Any]] = []
    http_status_ok_count = 0
    error_count = 0
    signals_returned_total = 0
    all_i2_ok = True
    all_i4_ok = True
    all_i6_ok = True
    all_i8_ok = True
    i6_enforce_gates_verified = False
    i9_loopback_only = False
    pre_warm_sections_ms = 0.0
    debug_snapshot: dict[str, Any] | None = None

    try:
        with service:
            host, port = service.address
            if host != '127.0.0.1':
                raise RuntimeError(f'expected loopback host 127.0.0.1, got {host!r}')
            i9_loopback_only = True
            if on_server_started is not None:
                on_server_started(host, port)

            # Probe check: /v1/health == 200 and enforce_gates=True default verified.
            health_status, _ = _http_get_json(host, port, '/v1/health')
            if health_status != 200:
                raise RuntimeError(f'expected HTTP 200 from /v1/health, got {health_status}')
            move_flag = getattr(handler, 'flags', {}).get('move')
            if move_flag is not None and move_flag.enabled:
                raise RuntimeError('enforce_gates=True probe failed: move flag is unexpectedly enabled')
            if any(f.enabled for f in default_flags().values()):
                raise RuntimeError('I6 violation: default_flags() mutated')
            i6_enforce_gates_verified = True

            # Pre-warm touched sections so unchanged sentences hit CachedEmbedder like a warm open doc.
            t_warm_0 = time.perf_counter()
            touched_sections = list(dict.fromkeys(doc.sentences[idx].section_id for idx in edit_indices))
            for sec_id in touched_sections:
                w_items = _section_items(sec_id)
                w_status, w_payload = _http_post_batch(host, port, w_items)
                if w_status != 200:
                    raise RuntimeError(
                        f'pre-warm POST /v1/batch failed with HTTP {w_status}: {w_payload!r}'
                    )
                _, w_i2, w_i4, w_i6, w_i8 = _validate_live_http_signals(
                    w_payload,
                    [it['id'] for it in w_items],
                    allow_move=False,
                )
                all_i2_ok = all_i2_ok and w_i2
                all_i4_ok = all_i4_ok and w_i4
                all_i6_ok = all_i6_ok and w_i6
                all_i8_ok = all_i8_ok and w_i8
            pre_warm_sections_ms = round((time.perf_counter() - t_warm_0) * 1000.0, 2)

            if reset_vram_fn is not None:
                reset_vram_fn()

            for step, sent_idx in enumerate(edit_indices):
                target = doc.sentences[sent_idx]
                blk_sents = block_sentences_by_id[target.block_id]
                current_text = blk_sents[target.index_in_block]
                new_text = mutate_sentence(current_text, seed=seed, edit_step=step)
                new_hash = node_hash(new_text)
                blk_sents[target.index_in_block] = new_text
                new_block_text = ' '.join(blk_sents)
                sec_rows = section_sentences_by_id[target.section_id]
                sec_rows[sent_idx_in_section[target.sentence_id]] = [
                    target.sentence_id,
                    new_text,
                    new_hash,
                ]

                t_seg_0 = time.perf_counter()
                seg_cache.get(new_block_text)
                dirty = dirty_set(doc.hierarchy, (target.sentence_id,))
                segment_dirty_ms = (time.perf_counter() - t_seg_0) * 1000.0

                items = _section_items(target.section_id)
                expected_ids = [it['id'] for it in items]

                if sync_fn is not None:
                    sync_fn()
                t_http_0 = time.perf_counter()
                status, payload = _http_post_batch(host, port, items)
                if sync_fn is not None:
                    sync_fn()
                e2e_http_ms = (time.perf_counter() - t_http_0) * 1000.0

                if status != 200:
                    error_count += 1
                    raise RuntimeError(
                        f'POST /v1/batch returned HTTP {status} on step {step}: {payload!r}'
                    )

                sig_count, s_i2, s_i4, s_i6, s_i8 = _validate_live_http_signals(
                    payload,
                    expected_ids,
                    allow_move=False,
                )
                all_i2_ok = all_i2_ok and s_i2
                all_i4_ok = all_i4_ok and s_i4
                all_i6_ok = all_i6_ok and s_i6
                all_i8_ok = all_i8_ok and s_i8

                srv_ms = _latest_tracker_sample(handler, 'batch_total')
                overhead_ms = max(0.0, e2e_http_ms - srv_ms) if srv_ms is not None else None

                if step >= warmup_edits:
                    http_status_ok_count += 1
                    signals_returned_total += sig_count
                    sample_row: dict[str, Any] = {
                        'edit_step': step - warmup_edits,
                        'sentence_index': sent_idx,
                        'sentence_id': target.sentence_id,
                        'section_id': target.section_id,
                        'items_sent': len(items),
                        'http_status': status,
                        'signals_returned': sig_count,
                        'segment_dirty_ms': segment_dirty_ms,
                        'e2e_http_ms': e2e_http_ms,
                        'dirty_sentences': len(dirty[Level.SENTENCE]),
                        'dirty_blocks': len(dirty[Level.BLOCK]),
                        'dirty_sections': len(dirty[Level.SECTION]),
                    }
                    if srv_ms is not None:
                        sample_row['server_batch_ms'] = srv_ms
                        sample_row['http_overhead_ms'] = overhead_ms
                    samples.append(sample_row)

            dbg_status, dbg_payload = _http_get_json(host, port, '/v1/debug')
            if dbg_status == 200:
                debug_snapshot = dbg_payload
    finally:
        if hasattr(handler, 'shutdown') and callable(handler.shutdown):
            handler.shutdown()

    e2e_summary = _summarize_ms([s['e2e_http_ms'] for s in samples])
    seg_summary = _summarize_ms([s['segment_dirty_ms'] for s in samples])
    srv_samples = [s['server_batch_ms'] for s in samples if 'server_batch_ms' in s]
    overhead_samples = [s['http_overhead_ms'] for s in samples if 'http_overhead_ms' in s]
    server_batch_summary = _summarize_ms(srv_samples) if srv_samples else None
    http_overhead_summary = _summarize_ms(overhead_samples) if overhead_samples else None

    i6_default_flags_untouched = all(not f.enabled for f in default_flags().values())
    peak_vram_mb = vram_mb_fn() if vram_mb_fn is not None else None
    peak_rss_mb = _peak_rss_mb()
    under_100ms_p50 = e2e_summary['p50_ms'] < _BUDGET_MS
    under_100ms_p95 = e2e_summary['p95_ms'] < _BUDGET_MS
    passes_100ms_target = bool(under_100ms_p95)

    return {
        'schema_version': 5,
        'mode': 'live-http',
        'warmup_edits': warmup_edits,
        'timed_edits': timed_edits,
        'seed': seed,
        'service_build_seconds': service_build_seconds,
        'pre_warm_sections_count': len(touched_sections),
        'pre_warm_sections_ms': pre_warm_sections_ms,
        'document': {
            'target_words': doc.target_words,
            'word_count': doc.word_count,
            'section_count': doc.section_count,
            'block_count': doc.block_count,
            'sentence_count': doc.sentence_count,
            'hierarchy_nodes': len(doc.hierarchy),
            'dirty_section_sentences_mean': round(
                float(statistics.fmean(s['items_sent'] for s in samples)), 2
            ),
        },
        'e2e_http_ms': e2e_summary,
        'server_batch_ms': server_batch_summary,
        'http_overhead_ms': http_overhead_summary,
        'segment_dirty_ms': seg_summary,
        'baseline_a830_comparison': {
            'a830_p50_ms': _A830_BASELINE_P50_MS,
            'a830_p95_ms': _A830_BASELINE_P95_MS,
            'a830_vram_mb': _A830_BASELINE_VRAM_MB,
            'delta_p50_ms': round(e2e_summary['p50_ms'] - _A830_BASELINE_P50_MS, 2),
            'delta_p95_ms': round(e2e_summary['p95_ms'] - _A830_BASELINE_P95_MS, 2),
        },
        'under_100ms_p50': under_100ms_p50,
        'under_100ms_p95': under_100ms_p95,
        'passes_100ms_target': passes_100ms_target,
        'http_status_ok_count': http_status_ok_count,
        'error_count': error_count,
        'signals_returned_total': signals_returned_total,
        'peak_vram_mb': peak_vram_mb,
        'peak_rss_mb': peak_rss_mb,
        'resources': {
            'peak_rss_mb': peak_rss_mb,
            'peak_vram_mb': peak_vram_mb,
        },
        'invariants': {
            'i2_sentence_only': bool(all_i2_ok),
            'i4_signals_valid': bool(all_i4_ok),
            'i6_enforce_gates_verified': bool(i6_enforce_gates_verified and all_i6_ok),
            'i6_default_flags_untouched': bool(i6_default_flags_untouched),
            'i8_no_aggregate_keys': bool(all_i8_ok),
            'i9_loopback_only': bool(i9_loopback_only),
        },
        'debug_panel_snapshot': debug_snapshot,
        'samples': samples,
    }


def render_live_http_section(
    record: Mapping[str, Any],
    *,
    json_sha256: str | None = None,
) -> str:
    """Render the IR-04 live HTTP Stage-1 Workbench 100k-word latency section."""
    hw = record.get('hardware') or {}
    model_info = record.get('model') or {}
    doc = record.get('document') or {}
    res = record.get('resources') or {}
    e2e = record['e2e_http_ms']
    srv = record.get('server_batch_ms')
    overhead = record.get('http_overhead_ms')
    seg = record.get('segment_dirty_ms')
    cmp_a830 = record.get('baseline_a830_comparison') or {}
    inv = record.get('invariants') or {}

    device_label = hw.get('gpu_name') or record.get('device') or 'cuda'
    precision = hw.get('precision', 'bfloat16')
    p50_ok = 'PASS (< 100 ms)' if e2e['p50_ms'] < _BUDGET_MS else 'OVER (>= 100 ms)'
    p95_ok = 'PASS (< 100 ms)' if e2e['p95_ms'] < _BUDGET_MS else 'OVER (>= 100 ms)'
    target_ok = 'PASS (< 100 ms)' if record.get('passes_100ms_target') else 'OVER (>= 100 ms)'

    peak_vram = record.get('peak_vram_mb', res.get('peak_vram_mb'))
    peak_rss = record.get('peak_rss_mb', res.get('peak_rss_mb'))

    lines: list[str] = [
        '## Live HTTP Stage-1 Workbench 100k-Word Keystroke Latency (`IR-04`, `R313/A902`)',
        '',
        (
            '- **Basis & Provenance:** `LLM-built / synthetic 100k-word scale verification (provisional)`, '
            '`expert_count = 0`, `$0.00` USD cloud spend, strictly offline loopback HTTP (`127.0.0.1`, `I9`), '
            'zero private corpus text, **not a gate verdict**. Exercises `service.live_analysis_server.build_live_analysis_service` '
            'over real loopback `POST /v1/batch` with `ModernBertFastPathScorer` eager `bf16` + `BAAI/bge-m3` `CachedEmbedder` '
            '+ `TwoLayerAnalysisHandler` (`enforce_gates=True` default preserved; `default_flags()` untouched per `I6`).'
        ),
        '',
        '### Environment, Stack & Resource Usage',
        '',
        '| Field | Value |',
        '| --- | --- |',
        f"| Lease ID (`gq`) | `{record.get('lease_id') or 'n/a'}` |",
        f"| Raw JSON SHA-256 | `{json_sha256 or 'n/a'}` |",
        f"| Device / Precision | `{device_label}` / `{precision}` |",
        f"| Platform | `{hw.get('platform', 'n/a')}` |",
        f"| Python / PyTorch | `{hw.get('python', 'n/a')}` / `{hw.get('torch', 'n/a')}` |",
        f"| Thread caps (`D-081` BLAS/OMP/MKL) | `{hw.get('openblas_num_threads')}` / `{hw.get('omp_num_threads')}` / `{hw.get('mkl_num_threads')}` |",
        f"| Warmup / Timed edits | `{record.get('warmup_edits')}` / `{record.get('timed_edits')}` |",
        f"| Embedder | `{model_info.get('embedder', DEFAULT_BGE_M3_MODEL_ID)}` (`CachedEmbedder`, `local_files_only=True`) |",
        f"| Fast classifier | `ModernBertFastPathScorer` (`model_version={model_info.get('model_version', 'n/a')}`, `operating_point={model_info.get('operating_point', 'strict_5pct')}`, `max_live_tokens={model_info.get('max_live_tokens', 1024)}`) |",
        f"| Document scale | `{_fmt_int(doc.get('word_count'))}` words, `{_fmt_int(doc.get('section_count'))}` sections, `{_fmt_int(doc.get('block_count'))}` blocks, `{_fmt_int(doc.get('sentence_count'))}` sentences (mean dirty section sent: `{doc.get('dirty_section_sentences_mean', 'n/a')}` sentences) |",
        f"| HTTP status OK / Errors / Signals returned | `{record.get('http_status_ok_count', 0)}` / `{record.get('error_count', 0)}` / `{record.get('signals_returned_total', 0)}` |",
        f"| Peak PyTorch VRAM (MB) | `{_fmt(peak_vram)}` |",
        f"| Peak RSS (MB) | `{_fmt(peak_rss)}` |",
        '',
        f'### Live Loopback HTTP `POST /v1/batch` Latency (`{device_label}`, `{precision}`)',
        '',
        '| Metric | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    if isinstance(seg, Mapping):
        lines.append(
            f"| Client segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | "
            f"{_fmt(seg.get('p50_ms'))} | {_fmt(seg.get('p95_ms'))} | {_fmt(seg.get('min_ms'))} | "
            f"{_fmt(seg.get('mean_ms'))} | {_fmt(seg.get('max_ms'))} |"
        )
    if isinstance(srv, Mapping):
        lines.append(
            f"| Server-side `_run_batch` (`batch_total`) | "
            f"{_fmt(srv.get('p50_ms'))} | {_fmt(srv.get('p95_ms'))} | {_fmt(srv.get('min_ms'))} | "
            f"{_fmt(srv.get('mean_ms'))} | {_fmt(srv.get('max_ms'))} |"
        )
    if isinstance(overhead, Mapping):
        lines.append(
            f"| Loopback HTTP + JSON round-trip overhead (`e2e_http_ms - server_batch_ms`) | "
            f"{_fmt(overhead.get('p50_ms'))} | {_fmt(overhead.get('p95_ms'))} | {_fmt(overhead.get('min_ms'))} | "
            f"{_fmt(overhead.get('mean_ms'))} | {_fmt(overhead.get('max_ms'))} |"
        )
    lines.append(
        f"| **E2E Loopback HTTP `POST /v1/batch` (`e2e_http_ms`)** | "
        f"**{_fmt(e2e.get('p50_ms'))}** | **{_fmt(e2e.get('p95_ms'))}** | "
        f"{_fmt(e2e.get('min_ms'))} | {_fmt(e2e.get('mean_ms'))} | {_fmt(e2e.get('max_ms'))} |"
    )

    a830_p50 = float(cmp_a830.get('a830_p50_ms', _A830_BASELINE_P50_MS))
    a830_p95 = float(cmp_a830.get('a830_p95_ms', _A830_BASELINE_P95_MS))
    delta_p50 = float(cmp_a830.get('delta_p50_ms', float(e2e['p50_ms']) - a830_p50))
    delta_p95 = float(cmp_a830.get('delta_p95_ms', float(e2e['p95_ms']) - a830_p95))

    lines.extend([
        '',
        '### Comparison vs `R313/A830` In-Process RTX 3090 Baseline (< 100 ms Target)',
        '',
        '| Path | p50 (ms) | p95 (ms) | p50 vs 100 ms | p95 vs 100 ms | Target (`passes_100ms_target`) | Peak VRAM (MB) |',
        '| --- | ---: | ---: | :---: | :---: | :---: | ---: |',
        f"| In-process `R313/A830` (`ModernBertFastPathScorer` eager `bf16` + `BGE-M3`) | {_fmt(a830_p50)} | {_fmt(a830_p95)} | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | {_fmt(_A830_BASELINE_VRAM_MB)} |",
        f"| Live HTTP `R313/A902` (`POST /v1/batch` loopback `127.0.0.1`) | {_fmt(e2e.get('p50_ms'))} | {_fmt(e2e.get('p95_ms'))} | {p50_ok} | {p95_ok} | {target_ok} | {_fmt(peak_vram)} |",
        '',
        f'- **Delta vs `A830` in-process baseline:** `p50` `{delta_p50:+.2f} ms`, `p95` `{delta_p95:+.2f} ms`.',
        (
            f"- **Invariants verified:** `I2` sentence-only=`{inv.get('i2_sentence_only')}`, "
            f"`I4` signals-valid=`{inv.get('i4_signals_valid')}`, "
            f"`I6` enforce_gates=`{inv.get('i6_enforce_gates_verified')}` & default_flags_untouched=`{inv.get('i6_default_flags_untouched')}`, "
            f"`I8` no-aggregate-keys=`{inv.get('i8_no_aggregate_keys')}`, "
            f"`I9` loopback-only=`{inv.get('i9_loopback_only')}`."
        ),
        '',
    ])
    return '\n'.join(lines)


def _cmd_live_http(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    ensure_untracked_output_path(out_path)

    hf_dir = Path(args.hf_model_dir).expanduser()
    if not hf_dir.is_dir():
        raise FileNotFoundError(f'HF model directory not found: {hf_dir}')

    sync_fn: Callable[[], None] | None = None
    reset_vram_fn: Callable[[], None] | None = None
    vram_mb_fn: Callable[[], float | None] | None = None
    hw_info: dict[str, Any] = {
        'platform': platform.platform(),
        'python': platform.python_version(),
        'torch': 'n/a',
        'gpu_name': None,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'precision': 'bfloat16' if args.device == 'cuda' else 'float32',
        'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS'),
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        'mkl_num_threads': os.environ.get('MKL_NUM_THREADS'),
    }
    if args.device == 'cuda':
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested for live-http but torch.cuda.is_available() is False')
        hw_info['torch'] = getattr(torch, '__version__', 'unknown')
        hw_info['gpu_name'] = torch.cuda.get_device_name(0)
        hw_info['torch_num_threads'] = torch.get_num_threads()
        sync_fn = torch.cuda.synchronize
        reset_vram_fn = torch.cuda.reset_peak_memory_stats
        vram_mb_fn = lambda: round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)

    from analysis.modernbert_fast_path import load_modernbert_metadata

    mb_meta = load_modernbert_metadata(
        hf_dir,
        operating_point=args.operating_point,
        apply_d191_overrides=True,
    )

    measurements = measure_live_http_latency(
        target_words=args.target_words,
        warmup_edits=args.warmup,
        timed_edits=args.edits,
        seed=args.seed,
        hf_model_dir=hf_dir,
        device=args.device,
        max_live_tokens=args.max_live_tokens,
        operating_point=args.operating_point,
        embedder=args.embedder,
        enable_marks=True,
        sync_fn=sync_fn,
        reset_vram_fn=reset_vram_fn,
        vram_mb_fn=vram_mb_fn,
    )

    payload: dict[str, Any] = {
        **measurements,
        'stack': f'live-http:{args.embedder}+modernbert-hf',
        'device': args.device,
        'lease_id': args.lease_id or os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE'),
        'hardware': hw_info,
        'model': {
            'embedder': DEFAULT_BGE_M3_MODEL_ID if args.embedder == 'bge-m3' else args.embedder,
            'classifier': 'modernbert-hf',
            'hf_model_dir': str(hf_dir),
            'model_version': mb_meta.model_version,
            'operating_point': args.operating_point,
            'max_live_tokens': args.max_live_tokens,
        },
    }
    _atomic_write_json(out_path, payload, mode=0o600)
    return 0


def _cmd_parity_check(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    ensure_untracked_output_path(out_path)
    result = run_public_ood_parity_check(
        args.hf_model_dir,
        sections_jsonl=args.sections_jsonl,
        n_sections=args.n_sections,
        device=args.device,
        operating_point=args.operating_point,
        compile_model=args.compile_modernbert,
        compile_mode=args.compile_mode,
    )
    if args.lease_id:
        result['lease_id'] = args.lease_id
    _atomic_write_json(out_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result['passes_parity_gates'] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    ensure_untracked_output_path(out_path)

    embedder_kind = args.embedder
    classifier_kind = args.classifier
    precision = args.precision

    onnx_path: Path | None = None
    if classifier_kind == 'onnx':
        _check_positive_int(args.onnx_threads, 'onnx_threads')
        onnx_path = Path(args.onnx_path) if args.onnx_path else DEFAULT_DISTILLED_ONNX_PATH
        if not onnx_path.is_file():
            raise FileNotFoundError(f'ONNX classifier file not found: {onnx_path}')

    if embedder_kind == 'bge-m3':
        model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_BGE_M3_MODEL_DIR
        if not model_dir.is_dir():
            raise FileNotFoundError(f'model directory not found: {model_dir}')
        embedder: Any = BgeM3SentenceEmbedder(
            model_dir,
            device=args.device,
            max_length=args.max_length,
            precision=precision,
        )
        embedder_id = DEFAULT_BGE_M3_MODEL_ID
        embedder_version = DEFAULT_BGE_M3_REVISION
        embedder_pooling = 'cls'
    else:
        if not args.model_dir:
            raise ValueError('--model-dir is required when --embedder=modernbert')
        model_dir = Path(args.model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f'model directory not found: {model_dir}')
        embedder = ModernBertSentenceEmbedder(
            model_dir,
            device=args.device,
            max_length=args.max_length,
        )
        embedder_id = 'modernbert-base'
        embedder_version = 'ir04-bench-v1'
        embedder_pooling = 'mean'

    classifier_obj: LinearMoveClassifier | None = None
    classify_fn = None
    modernbert_scorer: Any | None = None
    classifier_load_seconds = 0.0
    classifier_meta: dict[str, Any] = {}

    if classifier_kind == 'modernbert-hf':
        from analysis.modernbert_fast_path import ModernBertFastPathScorer

        hf_dir = Path(args.hf_model_dir) if args.hf_model_dir else DEFAULT_HF_MODEL_DIR
        if not hf_dir.is_dir():
            raise FileNotFoundError(f'HF model directory not found: {hf_dir}')
        modernbert_scorer = ModernBertFastPathScorer(
            hf_dir,
            device=args.device,
            precision=precision,
            operating_point=args.operating_point,
            apply_d191_overrides=True,
            max_live_tokens=args.max_live_tokens,
            warmup_passes=2,
            compile_model=args.compile_modernbert,
            compile_mode=args.compile_mode,
        )
        mb_stats = modernbert_scorer.stats()
        classifier_load_seconds = modernbert_scorer.model_load_seconds
        classifier_meta = {
            'classifier': 'modernbert-hf',
            'classifier_head': f'modernbert-hf:{modernbert_scorer.model_version}',
            'hf_model_dir': str(modernbert_scorer.metadata.model_dir),
            'model_version': modernbert_scorer.model_version,
            'operating_point': modernbert_scorer.operating_point,
            'role_temperature': modernbert_scorer.metadata.temperatures['role'],
            'role_accept_tau': modernbert_scorer.role_accept_tau,
            'max_live_tokens': modernbert_scorer.max_live_tokens,
            'd191_overrides': dict(modernbert_scorer.metadata.applied_overrides),
            'compile_model': bool(mb_stats['compile_model']),
            'compile_mode': str(mb_stats['compile_mode']),
            'compiled': bool(mb_stats['compiled']),
            'compile_fallback_reason': mb_stats['compile_fallback_reason'],
            'compile_buckets': list(mb_stats['compile_buckets']),
            'compile_warmup_seconds': float(mb_stats['compile_warmup_seconds']),
        }
    elif classifier_kind == 'bundle':
        bundle_dir = Path(args.bundle_dir) if args.bundle_dir else DEFAULT_MV135P_BUNDLE_DIR
        if not bundle_dir.is_dir():
            raise FileNotFoundError(f'bundle directory not found: {bundle_dir}')
        scorer = BundleFastPathScorer(
            bundle_dir,
            device=args.device,
            precision=precision,
            apply_d191_overrides=True,
        )
        method_ref = f'mv135p-bundle:{scorer.metadata.bundle_sha256[:12]}'
        classify_fn = scorer.make_classify_fn(method_ref=method_ref)
        classifier_load_seconds = scorer.model_load_seconds
        classifier_meta = {
            'classifier': 'mv135p-r313-bundle',
            'classifier_head': method_ref,
            'bundle_dir': str(scorer.metadata.bundle_dir),
            'bundle_schema': scorer.metadata.schema,
            'bundle_sha256': scorer.metadata.bundle_sha256,
            'manifest_sha256': scorer.metadata.manifest_sha256,
            'calibration_sha256': scorer.metadata.calibration_sha256,
            'role_temperature': scorer.metadata.temperatures['role'],
            'role_accept_tau': scorer.metadata.role_accept_tau,
            'd191_overrides': dict(scorer.metadata.applied_overrides),
        }
    elif classifier_kind == 'onnx':
        assert onnx_path is not None
        onnx_clf, classifier_load_seconds, onnx_sha256 = load_onnx_classifier(
            onnx_path,
            intra_op_num_threads=args.onnx_threads,
        )
        if onnx_clf.dim != embedder.dims:
            raise ValueError(
                f'ONNX classifier dims {onnx_clf.dim} != embedder dims {embedder.dims}'
            )
        method_ref = f'pt05-onnx-distilled:{onnx_sha256[:12]}'
        classify_fn = make_onnx_fast_path_classifier(onnx_clf, method_ref=method_ref)
        classifier_meta = {
            'classifier': 'onnx-distilled',
            'classifier_head': method_ref,
            'onnx_path': str(onnx_path),
            'onnx_sha256': onnx_sha256,
            'onnx_threads': args.onnx_threads,
            'model_type': onnx_clf.kind,
            'labels': list(onnx_clf.labels),
            'dims': onnx_clf.dim,
            'calibration': onnx_clf.calibrator_method,
            'classifier_load_seconds': classifier_load_seconds,
        }
    else:
        t_cls_0 = time.perf_counter()
        classifier_obj = LinearMoveClassifier(dims=embedder.dims, seed=args.seed)
        classifier_load_seconds = round(time.perf_counter() - t_cls_0, 4)
        classifier_meta = {
            'classifier': 'synthetic-linear-head',
            'classifier_head': classifier_obj.method_ref,
        }

    with tempfile.TemporaryDirectory(prefix='ir04_lmdb_') as tmp_dir:
        measurements = measure_fast_path_latency(
            target_words=args.target_words,
            embedder=embedder,
            classifier=classifier_obj,
            classify_fn=classify_fn,
            modernbert_scorer=modernbert_scorer,
            lmdb_dir=Path(tmp_dir) / 'vectors.lmdb',
            warmup_edits=args.warmup,
            timed_edits=args.edits,
            seed=args.seed,
            model_id=embedder_id,
            model_version=embedder_version,
            sync_fn=embedder.sync,
            reset_vram_fn=embedder.reset_peak_vram,
            vram_mb_fn=embedder.peak_vram_mb,
            with_redundancy=args.with_redundancy,
            redundancy_warmup=args.redundancy_warmup,
            redundancy_runs=args.redundancy_runs,
            redundancy_threshold=args.redundancy_threshold,
            redundancy_limit=args.redundancy_limit,
        )

    embedder_load_seconds = getattr(embedder, 'model_load_seconds', 0.0)
    is_prod_stack = embedder_kind == 'bge-m3' and classifier_kind == 'bundle'
    if classifier_kind == 'modernbert-hf':
        schema_version = 4
    elif classifier_kind == 'onnx' or args.with_redundancy:
        schema_version = 3
    elif is_prod_stack:
        schema_version = 2
    else:
        schema_version = 1
    payload = {
        'schema_version': schema_version,
        'stack': f'{embedder_kind}+{classifier_kind}',
        'device': args.device,
        'lease_id': args.lease_id or os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE'),
        'hardware': embedder.hardware_info(),
        'model': {
            'embedder': embedder_id,
            'embedder_pooling': embedder_pooling,
            'model_dir': str(model_dir),
            'max_length': args.max_length,
            'dims': embedder.dims,
            'file_sha256s': model_file_sha256s(model_dir),
            **classifier_meta,
        },
        'model_load_seconds': {
            'embedder': embedder_load_seconds,
            'classifier': classifier_load_seconds,
            'total': round(embedder_load_seconds + classifier_load_seconds, 4),
        },
        **measurements,
    }
    _atomic_write_json(out_path, payload)
    return 0


def _cmd_render_section(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    raw_bytes = in_path.read_bytes()
    data = json.loads(raw_bytes.decode('utf-8'))
    if args.lease_id:
        data['lease_id'] = args.lease_id
    digest = hashlib.sha256(raw_bytes).hexdigest()
    model_info = data.get('model') or {}
    is_live_http = (
        getattr(args, 'command', None) == 'render-live-http-section'
        or data.get('mode') == 'live-http'
        or 'e2e_http_ms' in data
    )
    is_distilled = (
        getattr(args, 'command', None) == 'render-distilled-section'
        or model_info.get('classifier') == 'onnx-distilled'
        or 'onnx_sha256' in model_info
        or str(data.get('stack', '')).endswith('+onnx')
    )
    if is_live_http:
        section_md = render_live_http_section(data, json_sha256=digest)
    elif is_distilled:
        section_md = render_distilled_stack_section(data, json_sha256=digest)
    else:
        section_md = render_production_stack_section(data, json_sha256=digest)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(section_md, encoding='utf-8')
    else:
        sys.stdout.write(section_md)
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
    p_bench.add_argument('--embedder', choices=('modernbert', 'bge-m3'), default='modernbert')
    p_bench.add_argument('--model-dir', default=None)
    p_bench.add_argument('--classifier', choices=('linear', 'bundle', 'onnx', 'modernbert-hf'), default='linear')
    p_bench.add_argument('--bundle-dir', default=None)
    p_bench.add_argument('--hf-model-dir', default=str(DEFAULT_HF_MODEL_DIR))
    p_bench.add_argument('--max-live-tokens', type=int, default=1024)
    p_bench.add_argument('--operating-point', choices=('strict_5pct', 'balanced_10pct'), default='strict_5pct')
    p_bench.add_argument('--compile-modernbert', action='store_true', default=False)
    p_bench.add_argument(
        '--compile-mode',
        choices=('default', 'reduce-overhead', 'max-autotune-no-cudagraphs'),
        default='default',
    )
    p_bench.add_argument('--onnx-path', default=str(DEFAULT_DISTILLED_ONNX_PATH))
    p_bench.add_argument('--onnx-threads', type=int, default=1)
    p_bench.add_argument('--precision', choices=('bf16', 'fp32'), default=None)
    p_bench.add_argument('--out', required=True)
    p_bench.add_argument('--target-words', type=int, default=100_000)
    p_bench.add_argument('--warmup', type=int, default=5)
    p_bench.add_argument('--edits', type=int, default=30)
    p_bench.add_argument('--seed', type=int, default=20261215)
    p_bench.add_argument('--max-length', type=int, default=512)
    p_bench.add_argument('--lease-id', default=None)
    p_bench.add_argument('--with-redundancy', action='store_true', default=False)
    p_bench.add_argument('--redundancy-warmup', type=int, default=3)
    p_bench.add_argument('--redundancy-runs', type=int, default=10)
    p_bench.add_argument('--redundancy-threshold', type=float, default=0.85)
    p_bench.add_argument('--redundancy-limit', type=int, default=50)
    p_bench.set_defaults(func=_cmd_bench)

    p_report = sub.add_parser('report', help='Render Markdown report from GPU & CPU JSONs.')
    p_report.add_argument('--gpu', required=True)
    p_report.add_argument('--cpu', required=True)
    p_report.add_argument('--out', required=True)
    p_report.add_argument('--gpu-lease-id', default=None)
    p_report.add_argument('--cpu-lease-id', default=None)
    p_report.set_defaults(func=_cmd_report)

    p_sec = sub.add_parser(
        'render-section',
        help='Render a production or distilled ONNX Markdown section from JSON.',
    )
    p_sec.add_argument('--input', required=True)
    p_sec.add_argument('--out', default=None)
    p_sec.add_argument('--lease-id', default=None)
    p_sec.set_defaults(func=_cmd_render_section)

    p_dist = sub.add_parser(
        'render-distilled-section',
        help='Render the distilled ONNX + RD-01 Markdown section from JSON.',
    )
    p_dist.add_argument('--input', required=True)
    p_dist.add_argument('--out', default=None)
    p_dist.add_argument('--lease-id', default=None)
    p_dist.set_defaults(func=_cmd_render_section)

    p_parity = sub.add_parser(
        'parity-check',
        help='Run 60-section public OOD parity check against AutoModel.from_pretrained(...).predict().',
    )
    p_parity.add_argument('--hf-model-dir', default=str(DEFAULT_HF_MODEL_DIR))
    p_parity.add_argument('--sections-jsonl', default=str(DEFAULT_PUBLIC_OOD_SECTIONS_JSONL))
    p_parity.add_argument('--n-sections', type=int, default=60)
    p_parity.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p_parity.add_argument('--operating-point', choices=('strict_5pct', 'balanced_10pct'), default='strict_5pct')
    p_parity.add_argument('--compile-modernbert', action='store_true', default=False)
    p_parity.add_argument(
        '--compile-mode',
        choices=('default', 'reduce-overhead', 'max-autotune-no-cudagraphs'),
        default='default',
    )
    p_parity.add_argument('--lease-id', default=None)
    p_parity.add_argument('--out', required=True)
    p_parity.set_defaults(func=_cmd_parity_check)

    p_live = sub.add_parser(
        'live-http',
        help='Run 100k-word keystroke latency benchmark over live loopback HTTP POST /v1/batch.',
    )
    p_live.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p_live.add_argument('--embedder', choices=('bge-m3', 'hash-stub'), default='bge-m3')
    p_live.add_argument('--hf-model-dir', default=str(DEFAULT_HF_MODEL_DIR))
    p_live.add_argument('--max-live-tokens', type=int, default=1024)
    p_live.add_argument(
        '--operating-point',
        choices=('strict_5pct', 'balanced_10pct'),
        default='strict_5pct',
    )
    p_live.add_argument('--target-words', type=int, default=100_000)
    p_live.add_argument('--warmup', type=int, default=5)
    p_live.add_argument('--edits', type=int, default=30)
    p_live.add_argument('--seed', type=int, default=20261215)
    p_live.add_argument('--lease-id', default=None)
    p_live.add_argument('--out', required=True)
    p_live.set_defaults(func=_cmd_live_http)

    p_live_sec = sub.add_parser(
        'render-live-http-section',
        help='Render the live HTTP Stage-1 Workbench Markdown section from JSON.',
    )
    p_live_sec.add_argument('--input', required=True)
    p_live_sec.add_argument('--out', default=None)
    p_live_sec.add_argument('--lease-id', default=None)
    p_live_sec.set_defaults(func=_cmd_render_section)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
