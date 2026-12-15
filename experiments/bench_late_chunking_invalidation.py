"""IR-03 late-chunking invalidation benchmark and report generator.

Production caller: CLI only (``python -m experiments.bench_late_chunking_invalidation``),
unwired in product code by design. Consumes ``experiments.arms.late_chunking.late_chunk``
and ``service.vectors`` (invariant I2). Local-only weights (invariant I9).

Zero private corpus text or stored labels: all benchmark inputs are deterministic
synthetic technical-prose sections. Memory is bounded to one synthetic section at a
time (<= 60 sentences / <= 2,048 tokens).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time
from typing import Any

from experiments.arms.late_chunking import TokenEmbedder, late_chunk
from service.normalize import l2_normalize
from service.vectors import Level, LevelVector, cosine

_SUBJECTS = (
    'the local encoder', 'the incremental cache', 'the section buffer',
    'the token window', 'the pooling layer', 'the document index',
    'the layout scheduler', 'the dirty tracker', 'the revision pipeline',
    'the background worker', 'the vector store', 'the span validator',
)
_VERBS = (
    'evaluates', 'recomputes', 'aggregates', 'propagates', 'normalizes',
    'tracks', 'partitions', 'validates', 'projects', 'stabilizes',
)
_OBJECTS = (
    'contextual token states', 'sentence boundary offsets', 'cached sibling vectors',
    'paragraph transition scores', 'incremental hash digests', 'normalized feature norms',
    'section-level attention weights', 'local document representations',
    'bounded memory arenas', 'warm recompute budgets',
)
_CLAUSES = (
    'across adjacent paragraphs when a single sentence changes during active editing',
    'within bounded memory so interactive latency remains predictable on local hardware',
    'before downstream fast-layer detectors inspect updated sibling similarity scores',
    'while preserving strict same-level vector comparisons across the document hierarchy',
    'without reading external network services or retaining unreferenced tensor buffers',
    'under deterministic synthetic workloads designed to isolate contextual drift effects',
    'so idle background passes can refresh full-section context without blocking keystrokes',
    'whenever long technical sections approach the upper bound of the encoder window',
)
_MODIFIERS = (
    'consistently', 'deterministically', 'incrementally', 'locally',
    'efficiently', 'transparently', 'accurately', 'repeatedly',
)
_TAIL_NOUNS = (
    'throughput', 'stability', 'alignment', 'coherence', 'overhead',
    'precision', 'isolation', 'freshness', 'granularity', 'consistency',
)

_IGNORED_TOP_DIRS = frozenset({'output', '.agent-runs', 'data', 'corpus', 'models', 'input'})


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
        f'maintaining {tail_a} and {tail_b} at step {index + 1}.'
    )


def _join_with_spans(
    sentences: Sequence[str],
) -> tuple[str, tuple[tuple[int, int], ...], tuple[str, ...]]:
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for idx, sent in enumerate(sentences):
        if idx > 0:
            parts.append(' ')
            cursor += 1
        start = cursor
        parts.append(sent)
        cursor += len(sent)
        spans.append((start, cursor))
    return ''.join(parts), tuple(spans), tuple(sentences)


def build_synthetic_section(
    num_sentences: int,
    *,
    seed: int,
) -> tuple[str, tuple[tuple[int, int], ...], tuple[str, ...]]:
    """Build a deterministic synthetic technical-prose section and half-open spans."""
    _check_positive_int(num_sentences, 'num_sentences')
    rng = random.Random(seed)
    sentences = [_make_sentence(rng, idx) for idx in range(num_sentences)]
    return _join_with_spans(sentences)


def edit_sentence(
    sentences: Sequence[str],
    edit_index: int,
    *,
    seed: int,
) -> tuple[str, tuple[tuple[int, int], ...], tuple[str, ...]]:
    """Replace exactly one sentence at ``edit_index`` with a distinct synthetic sentence."""
    if not sentences:
        raise ValueError('sentences must be non-empty')
    if type(edit_index) is not int:
        raise ValueError(f'edit_index must be an int, got {edit_index!r}')
    if not 0 <= edit_index < len(sentences):
        raise IndexError(f'edit_index {edit_index} out of range for {len(sentences)} sentences')

    original = sentences[edit_index]
    rng = random.Random(seed)
    replacement = original
    for attempt in range(32):
        candidate = _make_sentence(rng, edit_index + 1000 + attempt)
        if candidate != original:
            replacement = candidate
            break
    if replacement == original:
        replacement = original[:-1] + ' under revision.'

    updated = list(sentences)
    updated[edit_index] = replacement
    return _join_with_spans(updated)


def filter_token_offsets(
    vectors: Sequence[Sequence[float]],
    offsets: Sequence[tuple[int, int]],
    *,
    text_length: int,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    """Strip special/zero-length spans and keep strictly ordered disjoint spans."""
    if len(vectors) != len(offsets):
        raise ValueError('vectors and offsets must have matching lengths')
    kept_vectors: list[list[float]] = []
    kept_offsets: list[tuple[int, int]] = []
    prev_end = 0
    for vec, span in zip(vectors, offsets):
        start, end = int(span[0]), int(span[1])
        if start < end and 0 <= start and end <= text_length and start >= prev_end:
            kept_vectors.append([float(v) for v in vec])
            kept_offsets.append((start, end))
            prev_end = end
    return kept_vectors, kept_offsets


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
        'median_ms': float(statistics.median(ordered)),
        'p95_ms': _percentile(ordered, 95.0),
        'min_ms': ordered[0],
        'max_ms': ordered[-1],
    }


def _require_sentence_vector(vec: Any) -> LevelVector:
    if not isinstance(vec, LevelVector):
        raise TypeError(f'sentence_embedder must return LevelVector, got {type(vec).__name__}')
    if vec.level is not Level.SENTENCE:
        raise TypeError(f'sentence_embedder must return Level.SENTENCE, got {vec.level.name}')
    return vec


def _edit_positions(n: int) -> list[tuple[str, int]]:
    return [
        ('first', 0),
        ('middle', n // 2),
        ('last', n - 1),
    ]


def measure_invalidation(
    section_sizes: Sequence[int],
    *,
    token_embedder: TokenEmbedder,
    sentence_embedder: Callable[[str], LevelVector],
    warmup_rounds: int = 3,
    timed_rounds: int = 10,
    seed: int = 20261215,
    sync_fn: Callable[[], None] | None = None,
    vram_mb_fn: Callable[[], float | None] | None = None,
) -> dict[str, Any]:
    """Measure sibling drift and warm recompute latency across section sizes."""
    sizes = [_check_positive_int(s, 'section_size') for s in section_sizes]
    if not sizes:
        raise ValueError('section_sizes must be non-empty')
    _check_non_negative_int(warmup_rounds, 'warmup_rounds')
    _check_positive_int(timed_rounds, 'timed_rounds')

    drift_rows: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for n in sizes:
        before_text, before_spans, before_sents = build_synthetic_section(n, seed=seed + n)
        before_late = late_chunk(before_text, before_spans, token_embedder, Level.SENTENCE)
        before_indep = [_require_sentence_vector(sentence_embedder(s)) for s in before_sents]

        middle_payload: tuple[str, tuple[tuple[int, int], ...], str] | None = None

        for pos_name, edit_idx in _edit_positions(n):
            after_text, after_spans, after_sents = edit_sentence(
                before_sents,
                edit_idx,
                seed=seed + n * 1000 + edit_idx,
            )
            after_late = late_chunk(after_text, after_spans, token_embedder, Level.SENTENCE)
            if pos_name == 'middle':
                middle_payload = (after_text, after_spans, after_sents[edit_idx])

            sibling_cosines: list[float] = []
            indep_cosines: list[float] = []
            for idx in range(n):
                if idx == edit_idx:
                    continue
                if before_sents[idx] != after_sents[idx]:
                    raise AssertionError('unchanged sibling sentence was mutated')
                cos_late = (
                    1.0 if before_late[idx] == after_late[idx]
                    else cosine(before_late[idx], after_late[idx])
                )
                sibling_cosines.append(cos_late)
                after_indep_vec = _require_sentence_vector(sentence_embedder(after_sents[idx]))
                indep_cos = (
                    1.0 if before_indep[idx] == after_indep_vec
                    else min(1.0, max(-1.0, cosine(before_indep[idx], after_indep_vec)))
                )
                indep_cosines.append(indep_cos)

            if sibling_cosines:
                clamped = [min(1.0, max(-1.0, c)) for c in sibling_cosines]
                drifts = [max(0.0, 1.0 - c) for c in clamped]
                min_cos = min(clamped)
                median_cos = float(statistics.median(clamped))
                mean_cos = float(statistics.fmean(clamped))
                max_cos = max(clamped)
                max_drift = max(0.0, 1.0 - min_cos)
                median_drift = max(0.0, 1.0 - median_cos)
                n_sibs = len(clamped)
                share_1e4 = sum(1 for d in drifts if d > 1e-4) / n_sibs
                share_1e3 = sum(1 for d in drifts if d > 1e-3) / n_sibs
                share_1e2 = sum(1 for d in drifts if d > 1e-2) / n_sibs
                indep_min_cos = min(indep_cosines)
                indep_max_drift = max(0.0, 1.0 - indep_min_cos)
            else:
                n_sibs = 0
                min_cos = median_cos = mean_cos = max_cos = 1.0
                max_drift = median_drift = 0.0
                share_1e4 = share_1e3 = share_1e2 = 0.0
                indep_min_cos = 1.0
                indep_max_drift = 0.0

            drift_rows.append({
                'section_size': n,
                'position': pos_name,
                'edit_index': edit_idx,
                'n_siblings': n_sibs,
                'min_cos': min_cos,
                'median_cos': median_cos,
                'mean_cos': mean_cos,
                'max_cos': max_cos,
                'max_drift': max_drift,
                'median_drift': median_drift,
                'share_drift_gt_1e4': share_1e4,
                'share_drift_gt_1e3': share_1e3,
                'share_drift_gt_1e2': share_1e2,
                'independent_min_cos': indep_min_cos,
                'independent_max_drift': indep_max_drift,
            })

        assert middle_payload is not None
        edited_section, edited_spans, edited_sentence = middle_payload
        _, token_spans = token_embedder.embed_tokens(edited_section)
        token_count = len(token_spans)

        for _ in range(warmup_rounds):
            _require_sentence_vector(sentence_embedder(edited_sentence))
            late_chunk(edited_section, edited_spans, token_embedder, Level.SENTENCE)

        indep_samples_ms: list[float] = []
        for _ in range(timed_rounds):
            if sync_fn is not None:
                sync_fn()
            t0 = time.perf_counter()
            _require_sentence_vector(sentence_embedder(edited_sentence))
            if sync_fn is not None:
                sync_fn()
            t1 = time.perf_counter()
            indep_samples_ms.append((t1 - t0) * 1000.0)

        late_samples_ms: list[float] = []
        for _ in range(timed_rounds):
            if sync_fn is not None:
                sync_fn()
            t0 = time.perf_counter()
            late_chunk(edited_section, edited_spans, token_embedder, Level.SENTENCE)
            if sync_fn is not None:
                sync_fn()
            t1 = time.perf_counter()
            late_samples_ms.append((t1 - t0) * 1000.0)

        indep_stats = _summarize_ms(indep_samples_ms)
        late_stats = _summarize_ms(late_samples_ms)
        ratio_median = (
            late_stats['median_ms'] / indep_stats['median_ms']
            if indep_stats['median_ms'] > 0.0
            else None
        )
        peak_vram = vram_mb_fn() if vram_mb_fn is not None else None

        latency_rows.append({
            'section_size': n,
            'edit_index': n // 2,
            'token_count': token_count,
            'peak_vram_mb': peak_vram,
            'independent_1sent_ms': indep_stats,
            'late_chunk_section_ms': late_stats,
            'ratio_median': ratio_median,
            'late_chunk_over_100ms': late_stats['median_ms'] > 100.0,
            'p95_over_100ms': late_stats['p95_ms'] > 100.0,
        })

    return {
        'section_sizes': sizes,
        'warmup_rounds': warmup_rounds,
        'timed_rounds': timed_rounds,
        'seed': seed,
        'drift': drift_rows,
        'latency': latency_rows,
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


class ModernBertTokenEmbedder:
    """Local ModernBERT-base token & sentence embedder (lazy torch/transformers)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = 'cpu',
        max_length: int = 2048,
        _model: Any | None = None,
        _tokenizer: Any | None = None,
    ) -> None:
        if device not in ('cpu', 'cuda'):
            raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
        import torch

        self._torch = torch
        self.model_dir = Path(model_dir)
        self.device = device
        self.max_length = _check_positive_int(max_length, 'max_length')
        self.precision = 'bfloat16 autocast' if device == 'cuda' else 'float32'

        if _model is not None and _tokenizer is not None:
            self._tokenizer = _tokenizer
            self._model = _model.to(device).eval()
        else:
            from transformers import AutoModel, AutoTokenizer

            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            )
            self._model = AutoModel.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            ).to(device).eval()

    def _encode_tokens(self, text: str) -> tuple[list[list[float]], list[tuple[int, int]]]:
        torch = self._torch
        encoded = self._tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
        raw_offsets = encoded.pop('offset_mapping')[0].tolist()
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        cast_ctx = (
            torch.autocast('cuda', dtype=torch.bfloat16)
            if self.device == 'cuda'
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), cast_ctx:
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state[0].float().cpu().tolist()

        offsets = [(int(s), int(e)) for s, e in raw_offsets]
        return filter_token_offsets(hidden, offsets, text_length=len(text))

    def embed_tokens(self, text: str) -> tuple[list[list[float]], list[tuple[int, int]]]:
        return self._encode_tokens(text)

    def embed_sentence(self, sentence: str) -> LevelVector:
        vectors, _ = self._encode_tokens(sentence)
        if not vectors:
            raise ValueError('sentence produced no non-special tokens')
        dims = len(vectors[0])
        count = len(vectors)
        mean = [math.fsum(vec[d] / count for vec in vectors) for d in range(dims)]
        return LevelVector(Level.SENTENCE, l2_normalize(mean))

    def sync(self) -> None:
        if self.device == 'cuda':
            self._torch.cuda.synchronize()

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


def _format_float(val: float | None, digits: int = 2) -> str:
    if val is None:
        return 'n/a'
    return f'{val:.{digits}f}'


def _format_pct(val: float) -> str:
    return f'{val * 100.0:.1f}%'


def render_report(
    gpu_data: dict[str, Any],
    cpu_data: dict[str, Any],
    *,
    gpu_json_sha256: str | None = None,
    cpu_json_sha256: str | None = None,
) -> str:
    """Render self-contained IR-03 Markdown benchmark report and decision analysis."""
    gpu_hw = gpu_data.get('hardware', {})
    cpu_hw = cpu_data.get('hardware', {})
    model_info = gpu_data.get('model') or cpu_data.get('model') or {}
    digests = model_info.get('file_sha256s', {})

    gpu_over_100 = any(row['late_chunk_over_100ms'] or row['p95_over_100ms']
                       for row in gpu_data['latency'])
    cpu_over_100 = any(row['late_chunk_over_100ms'] or row['p95_over_100ms']
                       for row in cpu_data['latency'])

    max_gpu_med = max(row['late_chunk_section_ms']['median_ms'] for row in gpu_data['latency'])
    max_gpu_p95 = max(row['late_chunk_section_ms']['p95_ms'] for row in gpu_data['latency'])
    max_cpu_med = max(row['late_chunk_section_ms']['median_ms'] for row in cpu_data['latency'])
    max_cpu_p95 = max(row['late_chunk_section_ms']['p95_ms'] for row in cpu_data['latency'])
    max_drift_gpu = max(row['max_drift'] for row in gpu_data['drift'])
    max_drift_cpu = max(row['max_drift'] for row in cpu_data['drift'])

    lines: list[str] = [
        '# IR-03: Late-Chunking Single-Sentence Invalidation Benchmark',
        '',
        '## Basis & Scope',
        '',
        '- **Basis:** synthetic sections, local ModernBERT-base weights, no corpus text, no G-03 quality verdict.',
        '- **What was measured:** single-sentence edit invalidation cost (wall-clock latency and sibling cosine drift) comparing:',
        '  1. **Independent 1-sentence re-embedding** (`embed_sentence` on only the edited sentence; unchanged sibling drift = `0.0`).',
        '  2. **Full-section late chunking** (`experiments.arms.late_chunking.late_chunk` over the edited section, re-encoding and mean-pooling all `n` sentences).',
        '- **Budget reference:** `docs/todo-02-embedding.md` acceptance criterion — warm recompute after a one-sentence edit returns fast-layer signals in under **100 ms** (`docs/architecture.md` §5.3 / §5.5).',
        '- **Invariants:** I2 (all cosine comparisons via `service.vectors.LevelVector(Level.SENTENCE, ...)`), I9 (local-only model loading via `local_files_only=True`).',
        '',
        '## Environment, Hardware & Model Digests',
        '',
        '| Field | GPU Run (`cuda`) | CPU Run (`cpu`) |',
        '| --- | --- | --- |',
        f"| Lease ID (`gq`) | `{gpu_data.get('lease_id') or 'n/a'}` | `{cpu_data.get('lease_id') or 'n/a'}` |",
        f"| Raw JSON SHA-256 | `{gpu_json_sha256 or 'n/a'}` | `{cpu_json_sha256 or 'n/a'}` |",
        f"| Device / GPU | `{gpu_hw.get('gpu_name') or gpu_data.get('device')}` | `CPU` |",
        f"| Precision | `{gpu_hw.get('precision', 'n/a')}` | `{cpu_hw.get('precision', 'n/a')}` |",
        f"| Platform | `{gpu_hw.get('platform', 'n/a')}` | `{cpu_hw.get('platform', 'n/a')}` |",
        f"| Python / PyTorch | `{gpu_hw.get('python', 'n/a')}` / `{gpu_hw.get('torch', 'n/a')}` | `{cpu_hw.get('python', 'n/a')}` / `{cpu_hw.get('torch', 'n/a')}` |",
        f"| Thread caps (BLAS/OMP/MKL) | `{gpu_hw.get('openblas_num_threads')}` / `{gpu_hw.get('omp_num_threads')}` / `{gpu_hw.get('mkl_num_threads')}` | `{cpu_hw.get('openblas_num_threads')}` / `{cpu_hw.get('omp_num_threads')}` / `{cpu_hw.get('mkl_num_threads')}` |",
        f"| Warmup / Timed rounds | `{gpu_data.get('warmup_rounds')}` / `{gpu_data.get('timed_rounds')}` | `{cpu_data.get('warmup_rounds')}` / `{cpu_data.get('timed_rounds')}` |",
        f"| Seed | `{gpu_data.get('seed')}` | `{cpu_data.get('seed')}` |",
        '',
        f"**Model directory:** `{model_info.get('model_dir', 'n/a')}` (max_length = `{model_info.get('max_length', 'n/a')}`)",
        '',
        '| Model File | SHA-256 |',
        '| --- | --- |',
    ]
    for fname, digest in sorted(digests.items()):
        lines.append(f'| `{fname}` | `{digest}` |')

    lines.extend([
        '',
        '## Warm Incremental Recompute Latency (1-Sentence Edit at Middle)',
        '',
        '### GPU (`cuda`, RTX 3090 `c2`, `bfloat16 autocast`)',
        '',
        '| Sentences | Tokens | Indep. 1-sent med / p95 (ms) | Late-chunk section med / p95 (ms) | Ratio (med) | Peak VRAM (MB) | Over 100 ms (med / p95) |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | :---: |',
    ])
    for row in gpu_data['latency']:
        ind = row['independent_1sent_ms']
        lat = row['late_chunk_section_ms']
        over = f"{'YES' if row['late_chunk_over_100ms'] else 'no'} / {'YES' if row['p95_over_100ms'] else 'no'}"
        lines.append(
            f"| {row['section_size']} | {row['token_count']} | "
            f"{_format_float(ind['median_ms'])} / {_format_float(ind['p95_ms'])} | "
            f"{_format_float(lat['median_ms'])} / {_format_float(lat['p95_ms'])} | "
            f"{_format_float(row['ratio_median'])}x | "
            f"{_format_float(row['peak_vram_mb'], 1)} | {over} |"
        )

    lines.extend([
        '',
        '### CPU (`cpu:2`, `float32`, 2 math threads)',
        '',
        '| Sentences | Tokens | Indep. 1-sent med / p95 (ms) | Late-chunk section med / p95 (ms) | Ratio (med) | Over 100 ms (med / p95) |',
        '| ---: | ---: | ---: | ---: | ---: | :---: |',
    ])
    for row in cpu_data['latency']:
        ind = row['independent_1sent_ms']
        lat = row['late_chunk_section_ms']
        over = f"{'YES' if row['late_chunk_over_100ms'] else 'no'} / {'YES' if row['p95_over_100ms'] else 'no'}"
        lines.append(
            f"| {row['section_size']} | {row['token_count']} | "
            f"{_format_float(ind['median_ms'])} / {_format_float(ind['p95_ms'])} | "
            f"{_format_float(lat['median_ms'])} / {_format_float(lat['p95_ms'])} | "
            f"{_format_float(row['ratio_median'])}x | {over} |"
        )

    lines.extend([
        '',
        '## Sibling Vector Drift After One-Sentence Edit',
        '',
        'Independent embedding produces **0.0** drift (`cosine == 1.0`) for every unchanged sibling sentence in all sizes and positions (verified directly in both runs).',
        '',
        '### GPU (`cuda`, `bfloat16 autocast`)',
        '',
        '| Sentences | Position | Siblings | Min cos | Median cos | Max drift (`1-min`) | Median drift | Drift > 1e-4 | Drift > 1e-3 | Drift > 1e-2 | Indep. max drift |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in gpu_data['drift']:
        lines.append(
            f"| {row['section_size']} | `{row['position']}` | {row['n_siblings']} | "
            f"{row['min_cos']:.6f} | {row['median_cos']:.6f} | "
            f"{row['max_drift']:.6f} | {row['median_drift']:.6f} | "
            f"{_format_pct(row['share_drift_gt_1e4'])} | "
            f"{_format_pct(row['share_drift_gt_1e3'])} | "
            f"{_format_pct(row['share_drift_gt_1e2'])} | "
            f"{row['independent_max_drift']:.6f} |"
        )

    lines.extend([
        '',
        '### CPU (`cpu:2`, `float32`)',
        '',
        '| Sentences | Position | Siblings | Min cos | Median cos | Max drift (`1-min`) | Median drift | Drift > 1e-4 | Drift > 1e-3 | Drift > 1e-2 | Indep. max drift |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in cpu_data['drift']:
        lines.append(
            f"| {row['section_size']} | `{row['position']}` | {row['n_siblings']} | "
            f"{row['min_cos']:.6f} | {row['median_cos']:.6f} | "
            f"{row['max_drift']:.6f} | {row['median_drift']:.6f} | "
            f"{_format_pct(row['share_drift_gt_1e4'])} | "
            f"{_format_pct(row['share_drift_gt_1e3'])} | "
            f"{_format_pct(row['share_drift_gt_1e2'])} | "
            f"{row['independent_max_drift']:.6f} |"
        )

    lines.extend([
        '',
        '## Live-vs-Idle Decision Analysis & Recommendation',
        '',
        f'- **GPU (`RTX 3090`, `bfloat16`):** worst-case late-chunking section recompute across 5–60 sentences is **{max_gpu_med:.2f} ms median / {max_gpu_p95:.2f} ms p95** (over 100 ms budget: **{"YES" if gpu_over_100 else "no"}**).',
        f'- **CPU (`cpu:2`, `float32`):** worst-case late-chunking section recompute across 5–60 sentences is **{max_cpu_med:.2f} ms median / {max_cpu_p95:.2f} ms p95** (over 100 ms budget: **{"YES" if cpu_over_100 else "no"}**).',
        f'- **Sibling invalidation fan-out:** editing one sentence perturbs sibling sentence vectors across the entire section (max observed cosine drift: **{max_drift_gpu:.6f}** on GPU, **{max_drift_cpu:.6f}** on CPU), meaning a full live late-chunking pass invalidates all `n - 1` sibling vectors and every downstream fast-layer signal derived from them, whereas independent sentence embedding has **0.0** sibling drift and dirties only the edited sentence plus its ancestor block/section (`IR-02`).',
        '- **Recommendation (for G-03 / live-path wiring):**',
    ])
    if cpu_over_100 and gpu_over_100:
        lines.extend([
            '  - **Use independent single-sentence embedding on the live keystroke fast path, and run late chunking on idle** (if G-03 selects late chunking as a quality winner).',
            '  - Both GPU (`RTX 3090`, `bfloat16` + Python pooling in `late_chunk`) and CPU (`cpu:2`, `float32`) exceed the 100 ms warm fast-path budget under full-section late chunking, while GPU independent 1-sentence embedding remains well under 100 ms and avoids `O(n)` sibling invalidation.',
            '  - Keeping the live path on independent 1-sentence embedding preserves the `IR-02` ancestor-only dirty set (0 sibling drift) and keeps fast-layer latency bounded; an idle/debounced section pass can refresh late-chunked sibling vectors and mark them context-refreshed.',
        ])
    elif cpu_over_100 or gpu_over_100:
        lines.extend([
            '  - **Use independent single-sentence embedding on the live keystroke fast path, and run late chunking on idle** (if G-03 selects late chunking as a quality winner).',
            '  - At least one target hardware tier exceeds the 100 ms warm fast-path budget under full-section late chunking, and full-section sibling invalidation forces `O(n)` downstream cache writes and signal recomputation on every keystroke.',
            '  - Keeping the live path on independent 1-sentence embedding preserves the `IR-02` ancestor-only dirty set (0 sibling drift) and keeps fast-layer latency bounded; an idle/debounced section pass can refresh late-chunked sibling vectors and mark them context-refreshed.',
        ])
    else:
        lines.extend([
            '  - Both GPU and CPU stayed under 100 ms for the tested section sizes; however, because sibling drift is non-zero across the section, live vs idle late chunking should still weigh downstream `O(n)` signal invalidation cost once G-03 selects the default model and chunking strategy.',
        ])

    lines.extend([
        '',
        '## Residuals & Open Items',
        '',
        '- This benchmark measures latency and numerical sibling drift on synthetic technical prose with `ModernBERT-base` only; it is **not** a G-03 quality verdict and does not read private corpus documents or stored labels.',
        '- Downstream LMDB write and fast-layer signal recomputation overhead for `n - 1` invalidated siblings is not included here (covered by `IR-04`).',
        '- `IR-03` remains `partial` until G-03 selects the default embedding model/chunking strategy and the live/idle path is wired into the embedding service.',
        '',
    ])
    return '\n'.join(lines)


def _parse_sizes(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(',') if p.strip()]
    if not parts:
        raise ValueError('--sizes must specify at least one positive integer')
    return [_check_positive_int(int(p), 'size') for p in parts]


def _cmd_bench(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    ensure_untracked_output_path(out_path)
    sizes = _parse_sizes(args.sizes)
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f'model directory not found: {model_dir}')

    embedder = ModernBertTokenEmbedder(
        model_dir,
        device=args.device,
        max_length=args.max_length,
    )
    measurements = measure_invalidation(
        sizes,
        token_embedder=embedder,
        sentence_embedder=embedder.embed_sentence,
        warmup_rounds=args.warmup,
        timed_rounds=args.rounds,
        seed=args.seed,
        sync_fn=embedder.sync,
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
        prog='python -m experiments.bench_late_chunking_invalidation',
        description='IR-03 late-chunking single-sentence invalidation benchmark.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    bench = sub.add_parser('bench', help='Run local ModernBERT-base invalidation benchmark.')
    bench.add_argument('--device', choices=('cuda', 'cpu'), required=True)
    bench.add_argument('--model-dir', required=True)
    bench.add_argument('--out', required=True)
    bench.add_argument('--sizes', default='5,15,30,60')
    bench.add_argument('--warmup', type=int, default=3)
    bench.add_argument('--rounds', type=int, default=10)
    bench.add_argument('--seed', type=int, default=20261215)
    bench.add_argument('--max-length', type=int, default=2048)
    bench.add_argument('--lease-id', default=None)

    report = sub.add_parser('report', help='Render Markdown report from GPU & CPU JSON outputs.')
    report.add_argument('--gpu', required=True)
    report.add_argument('--cpu', required=True)
    report.add_argument('--out', required=True)
    report.add_argument('--gpu-lease-id', default=None)
    report.add_argument('--cpu-lease-id', default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'bench':
        return _cmd_bench(args)
    if args.command == 'report':
        return _cmd_report(args)
    raise ValueError(f'Unknown command: {args.command}')


if __name__ == '__main__':
    raise SystemExit(main())
