"""Tests for IR-04 100k-word fast-path latency benchmark (offline, synthetic)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from analysis.signal_gates import default_flags
from experiments.bench_fast_path_100k import (
    LinearMoveClassifier,
    build_synthetic_document,
    ensure_untracked_output_path,
    main,
    measure_fast_path_latency,
    mutate_sentence,
    render_report,
)
from service.dirty import Hierarchy
from service.normalize import l2_normalize
from service.vectors import Level, LevelVector

HAS_TORCH = importlib.util.find_spec('torch') is not None


class _FakeSentenceEmbedder:
    """Deterministic offline sentence embedder returning Level.SENTENCE vectors."""

    def __init__(self, dims: int = 16) -> None:
        self.dims = dims
        self.calls: list[str] = []

    def embed_sentence(self, text: str) -> LevelVector:
        self.calls.append(text)
        acc = [0.0] * self.dims
        for pos, ch in enumerate(text):
            code = ord(ch)
            for d in range(self.dims):
                acc[d] += math.sin((code + 1) * (d + 1) * 0.23 + pos * 0.11)
        if all(v == 0.0 for v in acc):
            acc[0] = 1.0
        return LevelVector(Level.SENTENCE, l2_normalize(acc))


class TestSyntheticDocument(unittest.TestCase):
    def test_word_count_target_and_hierarchy_validity(self) -> None:
        doc_a = build_synthetic_document(target_words=1_500, seed=20261215)
        doc_b = build_synthetic_document(target_words=1_500, seed=20261215)

        self.assertGreaterEqual(doc_a.word_count, 1_500)
        self.assertEqual(doc_a.word_count, doc_b.word_count)
        self.assertEqual(doc_a.section_count, doc_b.section_count)
        self.assertEqual(doc_a.block_count, doc_b.block_count)
        self.assertEqual(doc_a.sentence_count, doc_b.sentence_count)
        self.assertGreaterEqual(doc_a.section_count, 2)
        self.assertGreaterEqual(doc_a.block_count, doc_a.section_count)
        self.assertGreaterEqual(doc_a.sentence_count, doc_a.block_count)

        # Hierarchy.from_nodes validates section -> block -> sentence parent links.
        rebuilt = Hierarchy.from_nodes(doc_a.nodes)
        self.assertEqual(len(rebuilt), len(doc_a.nodes))
        self.assertEqual(
            len(doc_a.nodes),
            doc_a.section_count + doc_a.block_count + doc_a.sentence_count,
        )

        # Sentence text hashes match their sentence strings and belong to valid parents.
        for sent in doc_a.sentences[:20]:
            node = rebuilt.node(sent.sentence_id)
            self.assertIs(node.level, Level.SENTENCE)
            self.assertEqual(node.parent_id, sent.block_id)
            block_node = rebuilt.node(sent.block_id)
            self.assertIs(block_node.level, Level.BLOCK)
            self.assertEqual(block_node.parent_id, sent.section_id)
            sec_node = rebuilt.node(sent.section_id)
            self.assertIs(sec_node.level, Level.SECTION)
            self.assertIsNone(sec_node.parent_id)

    def test_100k_word_document_scale(self) -> None:
        doc = build_synthetic_document(target_words=100_000, seed=20261215)
        self.assertGreaterEqual(doc.word_count, 100_000)
        self.assertGreaterEqual(doc.section_count, 100)
        self.assertGreaterEqual(doc.sentence_count, 3_500)

    def test_invalid_target_words_rejected(self) -> None:
        for bad in (0, -100, True, False, 10.5):
            with self.assertRaises(ValueError):
                build_synthetic_document(target_words=bad)  # type: ignore[arg-type]

    def test_mutate_sentence_produces_distinct_sentence(self) -> None:
        doc = build_synthetic_document(target_words=600, seed=7)
        original = doc.sentences[0].text
        mutated = mutate_sentence(original, seed=7, edit_step=0)
        self.assertNotEqual(original, mutated)
        self.assertTrue(mutated.endswith('.'))


class TestFastPathMeasurement(unittest.TestCase):
    def test_end_to_end_pipeline_and_invariants(self) -> None:
        embedder = _FakeSentenceEmbedder(dims=16)
        classifier = LinearMoveClassifier(dims=16, seed=123)
        sync_calls = 0

        def _sync() -> None:
            nonlocal sync_calls
            sync_calls += 1

        with tempfile.TemporaryDirectory(prefix='ir04_test_') as tmp_dir:
            result = measure_fast_path_latency(
                target_words=1_200,
                embedder=embedder,
                classifier=classifier,
                lmdb_dir=Path(tmp_dir) / 'vectors.lmdb',
                warmup_edits=2,
                timed_edits=6,
                seed=20261215,
                sync_fn=_sync,
                vram_mb_fn=lambda: 123.4,
            )

        # Document & store stats
        doc_stats = result['document']
        self.assertGreaterEqual(doc_stats['word_count'], 1_200)
        self.assertEqual(doc_stats['lmdb_entries_before'], doc_stats['sentence_count'])
        self.assertGreater(doc_stats['lmdb_entries_after'], doc_stats['lmdb_entries_before'])
        self.assertGreater(doc_stats['lmdb_size_bytes_after'], 0)
        self.assertGreaterEqual(doc_stats['segcache_entries'], doc_stats['block_count'])

        # Every warmup + timed edit invoked the sentence embedder once (independent 1-sentence).
        self.assertEqual(len(embedder.calls), 2 + 6)
        self.assertGreater(sync_calls, 0)

        # Stage & total summaries and invariants
        latency = result['latency']
        for key in ('segment_ms', 'embed_ms', 'classify_reconcile_ms', 'total_ms'):
            stats = latency[key]
            self.assertLessEqual(stats['min_ms'], stats['p50_ms'])
            self.assertLessEqual(stats['p50_ms'], stats['p95_ms'])
            self.assertLessEqual(stats['p95_ms'], stats['max_ms'])
            self.assertGreaterEqual(stats['min_ms'], 0.0)
            self.assertGreaterEqual(stats['mean_ms'], stats['min_ms'])
            self.assertLessEqual(stats['mean_ms'], stats['max_ms'])

        samples = result['samples']
        self.assertEqual(len(samples), 6)
        for sample in samples:
            stage_sum = (
                sample['segment_ms']
                + sample['embed_ms']
                + sample['classify_reconcile_ms']
            )
            self.assertAlmostEqual(stage_sum, sample['total_ms'], places=6)
            self.assertEqual(sample['emitted_count'], 1)
            self.assertEqual(sample['visible_count'], 1)
            self.assertEqual(sample['dirty_sentences'], 1)
            self.assertEqual(sample['dirty_blocks'], 1)
            self.assertEqual(sample['dirty_sections'], 1)

        # Budget flags match p50/p95 against 100 ms
        self.assertEqual(
            result['under_100ms_p50'],
            latency['total_ms']['p50_ms'] < 100.0,
        )
        self.assertEqual(
            result['under_100ms_p95'],
            latency['total_ms']['p95_ms'] < 100.0,
        )
        self.assertGreater(result['resources']['peak_rss_mb'], 0.0)
        self.assertEqual(result['resources']['peak_vram_mb'], 123.4)

        # Invariant I6: default_flags() remain off even though benchmark enabled move locally.
        for flag in default_flags().values():
            self.assertFalse(flag.enabled)

    def test_classifier_enforces_sentence_level_i2(self) -> None:
        classifier = LinearMoveClassifier(dims=8, seed=1)
        block_vec = LevelVector(Level.BLOCK, l2_normalize([1.0] * 8))
        with self.assertRaises(TypeError):
            classifier.classify_vector('s1', block_vec)

    def test_rejects_non_sentence_embedder_vector_i2(self) -> None:
        class _WrongLevelEmbedder:
            dims = 8

            def embed_sentence(self, text: str) -> LevelVector:
                return LevelVector(Level.BLOCK, l2_normalize([1.0] * 8))

        classifier = LinearMoveClassifier(dims=8, seed=1)
        with tempfile.TemporaryDirectory(prefix='ir04_bad_lvl_') as tmp_dir:
            with self.assertRaises(TypeError):
                measure_fast_path_latency(
                    target_words=400,
                    embedder=_WrongLevelEmbedder(),
                    classifier=classifier,
                    lmdb_dir=Path(tmp_dir) / 'vectors.lmdb',
                    warmup_edits=0,
                    timed_edits=1,
                    seed=1,
                )


class TestOutputPathAndReport(unittest.TestCase):
    def test_refuses_tracked_repo_output_path(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            ensure_untracked_output_path(repo_root / 'experiments' / 'raw.json', repo_root=repo_root)
        # Ignored output/ directory is permitted.
        ensure_untracked_output_path(
            repo_root / 'output' / 'bench' / 'ir04-test.json',
            repo_root=repo_root,
        )

    def test_render_report_reads_dynamic_fields_from_json(self) -> None:
        def _fake_payload(device: str, gpu_name: str | None, lease_id: str, total_p50: float, total_p95: float) -> dict:
            return {
                'schema_version': 1,
                'device': device,
                'lease_id': lease_id,
                'warmup_edits': 5,
                'timed_edits': 30,
                'seed': 20261215,
                'hardware': {
                    'platform': 'Linux-test-x86_64',
                    'python': '3.12.3',
                    'torch': '2.15.0',
                    'gpu_name': gpu_name,
                    'cuda_visible_devices': '0' if device == 'cuda' else None,
                    'precision': 'bfloat16 autocast' if device == 'cuda' else 'float32',
                    'openblas_num_threads': '2',
                    'omp_num_threads': '2',
                    'mkl_num_threads': '2',
                    'torch_num_threads': 2,
                },
                'model': {
                    'model_dir': '/models/test-encoder',
                    'max_length': 512,
                    'dims': 768,
                    'classifier_head': 'ir04-synthetic-linear-head-v1',
                    'file_sha256s': {'config.json': 'aaa111', 'model.safetensors': 'bbb222'},
                },
                'document': {
                    'target_words': 100000,
                    'word_count': 101234,
                    'section_count': 142,
                    'block_count': 710,
                    'sentence_count': 4567,
                    'hierarchy_nodes': 5419,
                    'lmdb_entries_before': 4567,
                    'lmdb_entries_after': 4602,
                    'lmdb_size_bytes_after': 29500000,
                    'segcache_entries': 745,
                    'prepopulate_mode': 'deterministic_unit_vectors',
                    'prepopulate_ms': 420.5,
                },
                'latency': {
                    'segment_ms': {'p50_ms': 1.2, 'p95_ms': 1.8, 'min_ms': 0.9, 'mean_ms': 1.3, 'max_ms': 2.0},
                    'embed_ms': {'p50_ms': total_p50 - 2.0, 'p95_ms': total_p95 - 2.5, 'min_ms': 1.0, 'mean_ms': total_p50 - 1.9, 'max_ms': total_p95},
                    'classify_reconcile_ms': {'p50_ms': 0.8, 'p95_ms': 1.1, 'min_ms': 0.5, 'mean_ms': 0.8, 'max_ms': 1.2},
                    'total_ms': {'p50_ms': total_p50, 'p95_ms': total_p95, 'min_ms': total_p50 - 2.0, 'mean_ms': total_p50 + 0.5, 'max_ms': total_p95 + 1.0},
                },
                'under_100ms_p50': total_p50 < 100.0,
                'under_100ms_p95': total_p95 < 100.0,
                'resources': {
                    'peak_rss_mb': 912.4,
                    'peak_vram_mb': 615.2 if device == 'cuda' else None,
                },
            }

        gpu_payload = _fake_payload('cuda', 'Test Accelerator X900', 'lease-gpu-1', 24.5, 29.8)
        cpu_payload = _fake_payload('cpu', None, 'lease-cpu-2', 138.4, 152.9)

        md = render_report(
            gpu_payload,
            cpu_payload,
            gpu_json_sha256='gpu_sha_123',
            cpu_json_sha256='cpu_sha_456',
        )
        self.assertIn('Test Accelerator X900', md)
        self.assertNotIn('RTX 3090', md)
        self.assertIn('lease-gpu-1', md)
        self.assertIn('lease-cpu-2', md)
        self.assertIn('101,234', md)
        self.assertIn('4,567', md)
        self.assertIn('gpu_sha_123', md)
        self.assertIn('cpu_sha_456', md)
        self.assertIn('24.50', md)
        self.assertIn('152.90', md)
        self.assertIn('no corpus text', md)

        # CLI report subcommand writes file and applies lease overrides
        with tempfile.TemporaryDirectory(prefix='ir04_cli_') as tmp_dir:
            tmp = Path(tmp_dir)
            gpu_json = tmp / 'gpu.json'
            cpu_json = tmp / 'cpu.json'
            out_md = tmp / 'report.md'
            gpu_json.write_text(json.dumps(gpu_payload), encoding='utf-8')
            cpu_json.write_text(json.dumps(cpu_payload), encoding='utf-8')
            rc = main([
                'report',
                '--gpu', str(gpu_json),
                '--cpu', str(cpu_json),
                '--out', str(out_md),
                '--gpu-lease-id', 'override-gpu',
                '--cpu-lease-id', 'override-cpu',
            ])
            self.assertEqual(rc, 0)
            written = out_md.read_text(encoding='utf-8')
            self.assertIn('override-gpu', written)
            self.assertIn('override-cpu', written)


@unittest.skipUnless(HAS_TORCH, 'torch not installed in gate venv')
class TestTorchIntegrationSmoke(unittest.TestCase):
    def test_linear_head_and_tiny_torch_embedder_smoke(self) -> None:
        import torch

        class _TinyTorchEmbedder:
            dims = 16

            def __init__(self) -> None:
                torch.manual_seed(0)
                self._proj = torch.nn.Linear(16, 16, bias=False)

            def embed_sentence(self, text: str) -> LevelVector:
                base = torch.tensor(
                    [float((ord(text[i % len(text)]) % 31) + 1) for i in range(16)],
                    dtype=torch.float32,
                )
                with torch.inference_mode():
                    vec = self._proj(base).tolist()
                return LevelVector(Level.SENTENCE, l2_normalize(vec))

        embedder = _TinyTorchEmbedder()
        classifier = LinearMoveClassifier(dims=16, seed=9)
        with tempfile.TemporaryDirectory(prefix='ir04_torch_') as tmp_dir:
            res = measure_fast_path_latency(
                target_words=500,
                embedder=embedder,
                classifier=classifier,
                lmdb_dir=Path(tmp_dir) / 'vectors.lmdb',
                warmup_edits=1,
                timed_edits=2,
                seed=99,
            )
        self.assertEqual(len(res['samples']), 2)
        self.assertGreaterEqual(res['document']['word_count'], 500)


if __name__ == '__main__':
    unittest.main()
