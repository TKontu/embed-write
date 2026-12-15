"""Tests for IR-03 late-chunking invalidation benchmark (offline, synthetic)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from experiments.bench_late_chunking_invalidation import (
    build_synthetic_section,
    edit_sentence,
    ensure_untracked_output_path,
    filter_token_offsets,
    main,
    measure_invalidation,
    render_report,
)
from service.normalize import l2_normalize
from service.vectors import Level, LevelVector

HAS_TORCH = importlib.util.find_spec('torch') is not None


def _word_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    idx = 0
    length = len(text)
    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        start = idx
        while idx < length and not text[idx].isspace():
            idx += 1
        spans.append((start, idx))
    return spans


def _token_base_vector(token: str, dims: int = 8) -> list[float]:
    acc = [0.0] * dims
    for pos, ch in enumerate(token):
        code = ord(ch)
        for d in range(dims):
            acc[d] += math.sin((code + 1) * (d + 1) * 0.37 + pos * 0.19)
    return acc


class _ContextSensitiveFakeEmbedder:
    """Deterministic TokenEmbedder where every token mixes section context."""

    def __init__(self, dims: int = 8, mix_weight: float = 0.25) -> None:
        self.dims = dims
        self.mix_weight = mix_weight
        self.calls = 0

    def embed_tokens(self, text: str) -> tuple[list[list[float]], list[tuple[int, int]]]:
        self.calls += 1
        spans = _word_spans(text)
        base = [_token_base_vector(text[s:e], self.dims) for s, e in spans]
        if not base:
            return [], []
        n = len(base)
        global_mean = [
            math.fsum(vec[d] for vec in base) / n
            for d in range(self.dims)
        ]
        out: list[list[float]] = []
        for idx, vec in enumerate(base):
            prev_vec = base[idx - 1] if idx > 0 else vec
            next_vec = base[idx + 1] if idx + 1 < n else vec
            mixed = [
                (1.0 - self.mix_weight) * vec[d]
                + (self.mix_weight * 0.5) * global_mean[d]
                + (self.mix_weight * 0.25) * prev_vec[d]
                + (self.mix_weight * 0.25) * next_vec[d]
                for d in range(self.dims)
            ]
            out.append(mixed)
        return out, spans

    def embed_sentence(self, sentence: str) -> LevelVector:
        spans = _word_spans(sentence)
        base = [_token_base_vector(sentence[s:e], self.dims) for s, e in spans]
        n = len(base)
        mean = [math.fsum(vec[d] for vec in base) / n for d in range(self.dims)]
        return LevelVector(Level.SENTENCE, l2_normalize(mean))


class TestSyntheticSection(unittest.TestCase):
    def test_build_synthetic_section_spans_and_determinism(self) -> None:
        for size in (5, 15, 30, 60):
            text, spans, sentences = build_synthetic_section(size, seed=20261215)
            text2, spans2, sentences2 = build_synthetic_section(size, seed=20261215)
            self.assertEqual(text, text2)
            self.assertEqual(spans, spans2)
            self.assertEqual(sentences, sentences2)
            self.assertEqual(len(spans), size)
            self.assertEqual(len(sentences), size)

            prev_end = 0
            for (start, end), sent in zip(spans, sentences):
                self.assertGreaterEqual(start, prev_end)
                self.assertLess(start, end)
                self.assertLessEqual(end, len(text))
                self.assertEqual(text[start:end], sent)
                words = sent.split()
                self.assertGreaterEqual(len(words), 18)
                self.assertLessEqual(len(words), 28)
                prev_end = end

    def test_build_synthetic_section_rejects_invalid_sizes(self) -> None:
        for bad in (0, -3, True, False, 1.5):
            with self.assertRaises(ValueError):
                build_synthetic_section(bad, seed=1)  # type: ignore[arg-type]

    def test_edit_sentence_substitutes_only_target_and_preserves_siblings(self) -> None:
        _, _, sentences = build_synthetic_section(15, seed=42)
        for edit_idx in (0, 7, 14):
            text, spans, edited = edit_sentence(sentences, edit_idx, seed=99 + edit_idx)
            self.assertEqual(len(edited), len(sentences))
            self.assertEqual(len(spans), len(sentences))
            self.assertNotEqual(edited[edit_idx], sentences[edit_idx])
            for idx, (orig, curr) in enumerate(zip(sentences, edited)):
                if idx != edit_idx:
                    self.assertEqual(orig, curr)
            for (start, end), sent in zip(spans, edited):
                self.assertEqual(text[start:end], sent)

    def test_edit_sentence_rejects_bad_index(self) -> None:
        _, _, sentences = build_synthetic_section(5, seed=1)
        for bad in (-1, 5, True):
            with self.assertRaises((IndexError, ValueError)):
                edit_sentence(sentences, bad, seed=2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            edit_sentence([], 0, seed=2)


class TestMeasureInvalidation(unittest.TestCase):
    def test_sibling_drift_vs_zero_independent_drift_and_i2(self) -> None:
        embedder = _ContextSensitiveFakeEmbedder(dims=8, mix_weight=0.35)
        result = measure_invalidation(
            (5, 10),
            token_embedder=embedder,
            sentence_embedder=embedder.embed_sentence,
            warmup_rounds=1,
            timed_rounds=3,
            seed=20261215,
        )
        self.assertIn('drift', result)
        self.assertIn('latency', result)
        # 2 sizes * 3 positions (first, middle, last) = 6 drift entries
        self.assertEqual(len(result['drift']), 6)
        for row in result['drift']:
            n = row['section_size']
            self.assertEqual(row['n_siblings'], n - 1)
            self.assertLess(row['min_cos'], 1.0)
            self.assertGreater(row['max_drift'], 0.0)
            self.assertAlmostEqual(row['max_drift'], max(0.0, 1.0 - row['min_cos']), places=12)
            self.assertAlmostEqual(
                row['median_drift'], max(0.0, 1.0 - row['median_cos']), places=12
            )
            self.assertGreaterEqual(row['share_drift_gt_1e4'], row['share_drift_gt_1e3'])
            self.assertGreaterEqual(row['share_drift_gt_1e3'], row['share_drift_gt_1e2'])
            self.assertEqual(row['independent_max_drift'], 0.0)
            self.assertEqual(row['independent_min_cos'], 1.0)

    def test_i2_enforced_rejects_non_sentence_level_vector(self) -> None:
        embedder = _ContextSensitiveFakeEmbedder(dims=8)

        def wrong_level_embedder(sentence: str) -> LevelVector:
            vec = embedder.embed_sentence(sentence)
            return LevelVector(Level.BLOCK, vec.values)

        with self.assertRaises(TypeError):
            measure_invalidation(
                (5,),
                token_embedder=embedder,
                sentence_embedder=wrong_level_embedder,
                warmup_rounds=1,
                timed_rounds=2,
                seed=7,
            )

    def test_latency_summary_ratio_and_sync_invocation_counts(self) -> None:
        embedder = _ContextSensitiveFakeEmbedder(dims=8)
        sync_calls = 0

        def fake_sync() -> None:
            nonlocal sync_calls
            sync_calls += 1

        result = measure_invalidation(
            (5, 15),
            token_embedder=embedder,
            sentence_embedder=embedder.embed_sentence,
            warmup_rounds=2,
            timed_rounds=4,
            seed=20261215,
            sync_fn=fake_sync,
            vram_mb_fn=lambda: 123.4,
        )
        # For each size: timed_rounds independent steps (2 syncs each) +
        # timed_rounds late_chunk steps (2 syncs each) = 4 * timed_rounds per size.
        self.assertEqual(sync_calls, 2 * 4 * 4)
        self.assertEqual(len(result['latency']), 2)
        for row in result['latency']:
            indep = row['independent_1sent_ms']
            late = row['late_chunk_section_ms']
            for stats in (indep, late):
                self.assertLessEqual(stats['min_ms'], stats['median_ms'])
                self.assertLessEqual(stats['median_ms'], stats['p95_ms'])
                self.assertLessEqual(stats['p95_ms'], stats['max_ms'])
            expected_ratio = late['median_ms'] / indep['median_ms']
            self.assertAlmostEqual(row['ratio_median'], expected_ratio, places=9)
            self.assertEqual(row['late_chunk_over_100ms'], late['median_ms'] > 100.0)
            self.assertEqual(row['p95_over_100ms'], late['p95_ms'] > 100.0)
            self.assertGreater(row['token_count'], 0)
            self.assertEqual(row['peak_vram_mb'], 123.4)


class TestOffsetFilteringAndOutputGuards(unittest.TestCase):
    def test_filter_token_offsets_strips_special_and_zero_length(self) -> None:
        vectors = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
        offsets = [(0, 0), (0, 5), (6, 11), (0, 0)]
        kept_vecs, kept_offsets = filter_token_offsets(vectors, offsets, text_length=11)
        self.assertEqual(kept_offsets, [(0, 5), (6, 11)])
        self.assertEqual(kept_vecs, [[0.0, 1.0], [2.0, 2.0]])

    def test_ensure_untracked_output_path_refuses_tracked_repo_path(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tracked_candidate = repo_root / 'experiments' / 'results' / 'should-fail.json'
        with self.assertRaises(ValueError):
            ensure_untracked_output_path(tracked_candidate, repo_root=repo_root)

        ignored_candidate = repo_root / 'output' / 'bench' / 'ir03-test' / 'ok.json'
        ensure_untracked_output_path(ignored_candidate, repo_root=repo_root)

        with tempfile.TemporaryDirectory() as tmpdir:
            ensure_untracked_output_path(Path(tmpdir) / 'ok.json', repo_root=repo_root)

    def test_cli_bench_refuses_tracked_path(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tracked = str(repo_root / 'experiments' / 'results' / 'should-fail.json')
        with self.assertRaises(ValueError):
            main([
                'bench',
                '--device', 'cpu',
                '--model-dir', '/nonexistent',
                '--out', tracked,
            ])


class TestReportRendering(unittest.TestCase):
    def test_render_report_and_cli_report(self) -> None:
        def _sample_payload(device: str, lease_id: str, late_60_med: float) -> dict:
            return {
                'schema_version': 1,
                'device': device,
                'hardware': {
                    'platform': 'Linux-test',
                    'python': '3.12.3',
                    'gpu_name': 'NVIDIA GeForce RTX 3090' if device == 'cuda' else None,
                    'precision': 'bfloat16 autocast' if device == 'cuda' else 'float32',
                },
                'model': {
                    'model_dir': '/work/embed-write-train/ModernBERT-base/8949b909',
                    'max_length': 2048,
                    'file_sha256s': {
                        'config.json': 'aaa111',
                        'model.safetensors': 'bbb222',
                    },
                },
                'lease_id': lease_id,
                'seed': 20261215,
                'warmup_rounds': 3,
                'timed_rounds': 10,
                'section_sizes': [5, 60],
                'drift': [
                    {
                        'section_size': 5,
                        'position': 'middle',
                        'edit_index': 2,
                        'n_siblings': 4,
                        'min_cos': 0.991,
                        'median_cos': 0.996,
                        'mean_cos': 0.995,
                        'max_cos': 0.999,
                        'max_drift': 0.009,
                        'median_drift': 0.004,
                        'share_drift_gt_1e4': 1.0,
                        'share_drift_gt_1e3': 0.75,
                        'share_drift_gt_1e2': 0.0,
                        'independent_max_drift': 0.0,
                        'independent_min_cos': 1.0,
                    },
                    {
                        'section_size': 60,
                        'position': 'middle',
                        'edit_index': 30,
                        'n_siblings': 59,
                        'min_cos': 0.985,
                        'median_cos': 0.998,
                        'mean_cos': 0.997,
                        'max_cos': 0.9999,
                        'max_drift': 0.015,
                        'median_drift': 0.002,
                        'share_drift_gt_1e4': 0.9,
                        'share_drift_gt_1e3': 0.4,
                        'share_drift_gt_1e2': 0.05,
                        'independent_max_drift': 0.0,
                        'independent_min_cos': 1.0,
                    },
                ],
                'latency': [
                    {
                        'section_size': 5,
                        'edit_index': 2,
                        'token_count': 130,
                        'peak_vram_mb': 650.0 if device == 'cuda' else None,
                        'independent_1sent_ms': {
                            'median_ms': 4.0, 'p95_ms': 4.5, 'min_ms': 3.8, 'max_ms': 4.6,
                        },
                        'late_chunk_section_ms': {
                            'median_ms': 8.0, 'p95_ms': 9.0, 'min_ms': 7.5, 'max_ms': 9.2,
                        },
                        'ratio_median': 2.0,
                        'late_chunk_over_100ms': False,
                        'p95_over_100ms': False,
                    },
                    {
                        'section_size': 60,
                        'edit_index': 30,
                        'token_count': 1550,
                        'peak_vram_mb': 920.0 if device == 'cuda' else None,
                        'independent_1sent_ms': {
                            'median_ms': 5.0, 'p95_ms': 5.5, 'min_ms': 4.8, 'max_ms': 5.6,
                        },
                        'late_chunk_section_ms': {
                            'median_ms': late_60_med, 'p95_ms': late_60_med * 1.1,
                            'min_ms': late_60_med * 0.95, 'max_ms': late_60_med * 1.15,
                        },
                        'ratio_median': late_60_med / 5.0,
                        'late_chunk_over_100ms': late_60_med > 100.0,
                        'p95_over_100ms': (late_60_med * 1.1) > 100.0,
                    },
                ],
            }

        gpu_data = _sample_payload('cuda', 'lease-gpu-1', late_60_med=35.0)
        cpu_data = _sample_payload('cpu', 'lease-cpu-1', late_60_med=420.0)
        md = render_report(gpu_data, cpu_data)
        self.assertIn('IR-03', md)
        self.assertIn('lease-gpu-1', md)
        self.assertIn('lease-cpu-1', md)
        self.assertIn('aaa111', md)
        self.assertIn('100 ms', md)
        self.assertIn('no G-03 quality verdict', md)
        self.assertIn('Recommendation', md)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gpu_json = tmp / 'gpu.json'
            cpu_json = tmp / 'cpu.json'
            out_md = tmp / 'report.md'
            gpu_json.write_text(json.dumps(gpu_data), encoding='utf-8')
            cpu_json.write_text(json.dumps(cpu_data), encoding='utf-8')
            rc = main(['report', '--gpu', str(gpu_json), '--cpu', str(cpu_json), '--out', str(out_md)])
            self.assertEqual(rc, 0)
            rendered = out_md.read_text(encoding='utf-8')
            self.assertIn('IR-03', rendered)
            self.assertIn('lease-gpu-1', rendered)
            self.assertIn('lease-cpu-1', rendered)
            self.assertIn('Raw JSON SHA-256', rendered)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TestModernBertSmoke(unittest.TestCase):
    def test_modernbert_embedder_offset_filtering_and_normalization(self) -> None:
        import torch
        from experiments.bench_late_chunking_invalidation import ModernBertTokenEmbedder

        class _DummyOutput:
            def __init__(self, hidden: torch.Tensor) -> None:
                self.last_hidden_state = hidden

        class _DummyModel:
            def eval(self) -> '_DummyModel':
                return self

            def to(self, _device: str) -> '_DummyModel':
                return self

            def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> _DummyOutput:
                seq_len = input_ids.shape[1]
                hidden = torch.arange(1, seq_len * 4 + 1, dtype=torch.float32).reshape(1, seq_len, 4)
                return _DummyOutput(hidden)

        class _DummyTokenizer:
            def __call__(self, text: str, **_kwargs):
                spans = _word_spans(text)
                offsets = [(0, 0)] + spans + [(0, 0)]
                seq_len = len(offsets)
                return {
                    'input_ids': torch.ones((1, seq_len), dtype=torch.long),
                    'attention_mask': torch.ones((1, seq_len), dtype=torch.long),
                    'offset_mapping': torch.tensor([offsets], dtype=torch.long),
                }

        embedder = ModernBertTokenEmbedder(
            model_dir='/unused',
            device='cpu',
            _model=_DummyModel(),
            _tokenizer=_DummyTokenizer(),
        )
        vecs, offsets = embedder.embed_tokens('Alpha beta gamma.')
        self.assertEqual(offsets, [(0, 5), (6, 10), (11, 17)])
        self.assertEqual(len(vecs), 3)
        sent_vec = embedder.embed_sentence('Alpha beta gamma.')
        self.assertIs(sent_vec.level, Level.SENTENCE)
        norm = math.sqrt(math.fsum(v * v for v in sent_vec.values))
        self.assertAlmostEqual(norm, 1.0, places=6)


if __name__ == '__main__':
    unittest.main()
