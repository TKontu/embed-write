"""Tests for IR-04 100k-word fast-path latency benchmark (offline, synthetic)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analysis.bundle_fast_path import (
    BUNDLE_SCHEMA,
    load_bundle_metadata,
    make_bundle_fast_path_classifier,
)
from analysis.signal_gates import default_flags
from experiments.bench_fast_path_100k import (
    DEFAULT_BGE_M3_MODEL_DIR,
    DEFAULT_DISTILLED_ONNX_PATH,
    LinearMoveClassifier,
    build_parser,
    build_synthetic_document,
    ensure_untracked_output_path,
    load_onnx_classifier,
    main,
    make_onnx_fast_path_classifier,
    measure_fast_path_latency,
    measure_redundancy_scale,
    mutate_sentence,
    render_distilled_stack_section,
    render_production_stack_section,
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


def _write_synthetic_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    role_classes = ['background', 'claim', 'evidence', 'method', 'result', 'other']
    marks = ['hedged', 'states_own_conclusion']
    manifest = {
        'schema': BUNDLE_SCHEMA,
        'bundle_sha256': 'synthetic_bundle_sha_0123456789',
        'role_classes': role_classes,
        'marks': marks,
        'encoder': {'name': 'ModernBERT-large', 'attention': 'sdpa'},
        'input': {'max_tokens': 2048},
        'dropout': 0.1,
    }
    calibration = {
        'schema': BUNDLE_SCHEMA,
        'temperatures': {
            'role': 1.7187544612595582,
            'hedged': 1.2365209259631722,
            'states_own_conclusion': 1.422979423915388,
        },
        'role_accept_tau': 0.7301686230853879,
        'mark_thresholds': {
            'hedged': 0.40,
            'states_own_conclusion': 0.45,
        },
    }
    (bundle_dir / 'bundle_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (bundle_dir / 'calibration.json').write_text(json.dumps(calibration), encoding='utf-8')


class TestBgeM3AndBundleStack(unittest.TestCase):
    def test_zero_top_level_gpu_imports_in_gate_python(self) -> None:
        code = (
            'import sys, experiments.bench_fast_path_100k; '
            'bad = [m for m in ("torch", "transformers", "safetensors", "tokenizers") if m in sys.modules]; '
            'assert not bad, f"unexpected top-level imports: {bad}"'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_cli_parser_supports_bge_m3_and_bundle_options(self) -> None:
        parser = build_parser()
        # Backward-compatible default mode
        ns_legacy = parser.parse_args([
            'bench',
            '--device', 'cuda',
            '--model-dir', '/tmp/modernbert-base',
            '--out', '/tmp/out.json',
        ])
        self.assertEqual(ns_legacy.embedder, 'modernbert')
        self.assertEqual(ns_legacy.classifier, 'linear')
        self.assertEqual(ns_legacy.model_dir, '/tmp/modernbert-base')

        # New G-03 bge-m3 + MV-135p bundle mode
        ns_prod = parser.parse_args([
            'bench',
            '--device', 'cuda',
            '--embedder', 'bge-m3',
            '--classifier', 'bundle',
            '--bundle-dir', '/tmp/mv135p-bundle',
            '--precision', 'bf16',
            '--out', '/tmp/prod.json',
        ])
        self.assertEqual(ns_prod.embedder, 'bge-m3')
        self.assertEqual(ns_prod.classifier, 'bundle')
        self.assertEqual(ns_prod.bundle_dir, '/tmp/mv135p-bundle')
        self.assertEqual(ns_prod.precision, 'bf16')
        self.assertIsNone(ns_prod.model_dir)
        self.assertTrue(str(DEFAULT_BGE_M3_MODEL_DIR).endswith('5617a9f61b028005a4858fdac845db406aefb181'))

    def test_cli_bench_refuses_tracked_output_path_before_loading_models(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tracked_out = repo_root / 'experiments' / 'illegal_raw_output.json'
        with self.assertRaises(ValueError):
            main([
                'bench',
                '--device', 'cuda',
                '--embedder', 'bge-m3',
                '--classifier', 'bundle',
                '--bundle-dir', '/nonexistent/bundle',
                '--out', str(tracked_out),
            ])

    def test_measure_fast_path_with_bundle_classify_fn_and_stage_schema(self) -> None:
        embedder = _FakeSentenceEmbedder(dims=32)
        score_calls: list[list[str]] = []

        with tempfile.TemporaryDirectory(prefix='ir04_bundle_test_') as tmp_dir:
            tmp = Path(tmp_dir)
            bundle_dir = tmp / 'bundle'
            _write_synthetic_bundle(bundle_dir)
            metadata = load_bundle_metadata(bundle_dir, apply_d191_overrides=True)
            self.assertEqual(metadata.mark_thresholds['states_own_conclusion'], 0.50)
            self.assertAlmostEqual(metadata.temperatures['role'], 1.7187544612595582, places=6)
            self.assertAlmostEqual(metadata.role_accept_tau or 0.0, 0.7301686230853879, places=6)

            def _fake_score_fn(texts: list[str]) -> dict[str, object]:
                score_calls.append(list(texts))
                n = len(texts)
                return {
                    'role': [[0.1, 3.0, 0.2, -0.5, 0.0, -1.0] for _ in range(n)],
                    'marks': {
                        'hedged': [[1.0, -1.0] for _ in range(n)],
                        'states_own_conclusion': [[-0.2, 0.8] for _ in range(n)],
                    },
                }

            classify_fn = make_bundle_fast_path_classifier(
                _fake_score_fn,
                metadata=metadata,
                method_ref='mv135p-r313-bundle',
            )

            result = measure_fast_path_latency(
                target_words=1_200,
                embedder=embedder,
                classifier=None,
                classify_fn=classify_fn,
                lmdb_dir=tmp / 'vectors.lmdb',
                warmup_edits=2,
                timed_edits=5,
                seed=20261215,
                model_id='BAAI/bge-m3',
                model_version='5617a9f61b028005a4858fdac845db406aefb181',
                vram_mb_fn=lambda: 2456.78,
            )

        self.assertEqual(len(embedder.calls), 2 + 5)
        self.assertEqual(len(score_calls), 2 + 5)
        latency = result['latency']
        for key in ('segment_ms', 'embed_ms', 'embed_lmdb_ms', 'classify_reconcile_ms', 'total_ms'):
            self.assertIn(key, latency)
            st = latency[key]
            self.assertIn('p50_ms', st)
            self.assertIn('p95_ms', st)
            self.assertIn('max_ms', st)
        self.assertEqual(latency['embed_lmdb_ms'], latency['embed_ms'])

        self.assertIn('passes_100ms_target', result)
        self.assertIsInstance(result['passes_100ms_target'], bool)
        self.assertEqual(
            result['passes_100ms_target'],
            bool(latency['total_ms']['p50_ms'] < 100.0 and latency['total_ms']['p95_ms'] < 100.0),
        )
        self.assertEqual(result['resources']['peak_vram_mb'], 2456.78)
        self.assertGreater(result['resources']['peak_rss_mb'], 0.0)
        for sample in result['samples']:
            self.assertAlmostEqual(sample['embed_lmdb_ms'], sample['embed_ms'], places=6)
            self.assertEqual(sample['emitted_count'], 1)
            self.assertEqual(sample['visible_count'], 1)

        # Invariant I6: default_flags() untouched
        for flag in default_flags().values():
            self.assertFalse(flag.enabled)

    def test_render_production_stack_section_dynamic_fields(self) -> None:
        prod_payload = {
            'schema_version': 2,
            'stack': 'bge-m3+mv135p-bundle',
            'device': 'cuda',
            'lease_id': 'lease-prod-99',
            'warmup_edits': 5,
            'timed_edits': 30,
            'seed': 20261215,
            'passes_100ms_target': True,
            'under_100ms_p50': True,
            'under_100ms_p95': True,
            'hardware': {
                'platform': 'Linux-test-x86_64',
                'python': '3.12.3',
                'torch': '2.15.0+cu132',
                'gpu_name': 'Test Accelerator G3090',
                'precision': 'bfloat16 autocast',
                'openblas_num_threads': '4',
                'omp_num_threads': '4',
                'mkl_num_threads': '4',
            },
            'model': {
                'embedder': 'BAAI/bge-m3',
                'embedder_pooling': 'cls',
                'model_dir': '/cache/bge-m3',
                'dims': 1024,
                'max_length': 512,
                'classifier': 'mv135p-r313-bundle',
                'bundle_dir': '/work/embed-write/output/moves/mv135p-r313/bundle',
                'bundle_sha256': 'bundle_sha_abc',
                'role_temperature': 1.718754,
                'role_accept_tau': 0.730169,
                'd191_overrides': {'states_own_conclusion': 0.5},
            },
            'model_load_seconds': {
                'embedder': 1.42,
                'classifier': 0.88,
                'total': 2.30,
            },
            'document': {
                'target_words': 100000,
                'word_count': 100013,
                'section_count': 131,
                'block_count': 656,
                'sentence_count': 4302,
                'hierarchy_nodes': 5089,
                'lmdb_entries_before': 4302,
                'lmdb_entries_after': 4337,
                'lmdb_size_bytes_after': 36000000,
                'segcache_entries': 691,
                'prepopulate_mode': 'deterministic_unit_vectors',
                'prepopulate_ms': 1234.5,
            },
            'latency': {
                'segment_ms': {'p50_ms': 4.8, 'p95_ms': 6.1, 'min_ms': 3.5, 'mean_ms': 4.9, 'max_ms': 6.5},
                'embed_ms': {'p50_ms': 14.2, 'p95_ms': 16.0, 'min_ms': 13.1, 'mean_ms': 14.4, 'max_ms': 16.8},
                'embed_lmdb_ms': {'p50_ms': 14.2, 'p95_ms': 16.0, 'min_ms': 13.1, 'mean_ms': 14.4, 'max_ms': 16.8},
                'classify_reconcile_ms': {'p50_ms': 18.5, 'p95_ms': 21.3, 'min_ms': 17.0, 'mean_ms': 18.8, 'max_ms': 22.1},
                'total_ms': {'p50_ms': 37.5, 'p95_ms': 43.4, 'min_ms': 34.0, 'mean_ms': 38.1, 'max_ms': 45.2},
            },
            'resources': {
                'peak_rss_mb': 2100.5,
                'peak_vram_mb': 3850.25,
            },
        }
        section = render_production_stack_section(prod_payload, json_sha256='prod_sha_xyz')
        self.assertIn('BAAI/bge-m3', section)
        self.assertIn('mv135p', section)
        self.assertIn('Test Accelerator G3090', section)
        self.assertIn('lease-prod-99', section)
        self.assertIn('prod_sha_xyz', section)
        self.assertIn('3850.25', section)
        self.assertIn('2100.50', section)
        self.assertIn('1.42', section)
        self.assertIn('0.88', section)
        self.assertIn('37.50', section)
        self.assertIn('43.40', section)
        self.assertIn('PASS (< 100 ms)', section)
        self.assertIn('Basis:', section)
        self.assertIn('zero private corpus text', section)
        self.assertIn('I6', section)


class TestDistilledOnnxAndRedundancyStack(unittest.TestCase):
    def test_zero_top_level_ml_and_onnx_imports(self) -> None:
        code = (
            'import sys, experiments.bench_fast_path_100k; '
            'bad = [m for m in ("torch", "transformers", "safetensors", "tokenizers", "onnxruntime") if m in sys.modules]; '
            'assert not bad, f"unexpected top-level imports: {bad}"'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_cli_parser_supports_onnx_and_redundancy_options(self) -> None:
        parser = build_parser()
        ns_default = parser.parse_args([
            'bench',
            '--device', 'cuda',
            '--embedder', 'bge-m3',
            '--classifier', 'onnx',
            '--out', '/tmp/distilled.json',
        ])
        self.assertEqual(ns_default.classifier, 'onnx')
        self.assertEqual(ns_default.onnx_path, str(DEFAULT_DISTILLED_ONNX_PATH))
        self.assertEqual(ns_default.onnx_threads, 1)
        self.assertFalse(ns_default.with_redundancy)
        self.assertEqual(ns_default.redundancy_warmup, 3)
        self.assertEqual(ns_default.redundancy_runs, 10)
        self.assertAlmostEqual(ns_default.redundancy_threshold, 0.85)
        self.assertEqual(ns_default.redundancy_limit, 50)

        ns_red = parser.parse_args([
            'bench',
            '--device', 'cuda',
            '--embedder', 'bge-m3',
            '--classifier', 'onnx',
            '--onnx-path', '/tmp/custom.onnx',
            '--onnx-threads', '2',
            '--with-redundancy',
            '--redundancy-warmup', '1',
            '--redundancy-runs', '4',
            '--redundancy-threshold', '0.9',
            '--redundancy-limit', '25',
            '--out', '/tmp/distilled_rd.json',
        ])
        self.assertEqual(ns_red.onnx_path, '/tmp/custom.onnx')
        self.assertEqual(ns_red.onnx_threads, 2)
        self.assertTrue(ns_red.with_redundancy)
        self.assertEqual(ns_red.redundancy_warmup, 1)
        self.assertEqual(ns_red.redundancy_runs, 4)
        self.assertAlmostEqual(ns_red.redundancy_threshold, 0.9)
        self.assertEqual(ns_red.redundancy_limit, 25)

        ns_sec = parser.parse_args([
            'render-distilled-section',
            '--input', '/tmp/distilled_rd.json',
            '--lease-id', 'lease-123',
        ])
        self.assertEqual(ns_sec.input, '/tmp/distilled_rd.json')
        self.assertEqual(ns_sec.lease_id, 'lease-123')

    def test_missing_onnx_path_and_invalid_threads_fail_loudly(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_onnx_classifier('/nonexistent/path/to/model.onnx', intra_op_num_threads=1)

        with tempfile.TemporaryDirectory(prefix='ir04_onnx_bad_') as tmp_dir:
            dummy = Path(tmp_dir) / 'dummy.onnx'
            dummy.write_bytes(b'not-an-onnx')
            with self.assertRaises(ValueError):
                load_onnx_classifier(dummy, intra_op_num_threads=0)

    def test_tracked_repo_output_path_refused_in_onnx_mode(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tracked_out = repo_root / 'experiments' / 'illegal_onnx_out.json'
        with self.assertRaises(ValueError):
            main([
                'bench',
                '--device', 'cuda',
                '--embedder', 'bge-m3',
                '--classifier', 'onnx',
                '--onnx-path', '/nonexistent/model.onnx',
                '--out', str(tracked_out),
            ])

    def test_onnx_classifier_end_to_end_offline_and_i2(self) -> None:
        from analysis.calibration import TemperatureScaling
        from analysis.classifier_head import MLP
        from analysis.fast_path import DirtyNode
        from analysis.onnx_export import export_onnx
        from service.vectors import CrossLevelError

        dims = 16
        hidden = 8
        labels = ['background', 'claim', 'evidence', 'method']
        model = MLP(hidden=hidden)
        model.labels = list(labels)
        model.dim = dims
        model.params = {
            'w1': [[0.05 * ((r + c) % 5 - 2) for c in range(dims)] for r in range(hidden)],
            'b1': [0.01 * r for r in range(hidden)],
            'w2': [[0.04 * ((r + c) % 3 - 1) for c in range(hidden)] for r in range(len(labels))],
            'b2': [0.0, 0.2, -0.1, 0.05],
        }
        cal = TemperatureScaling()
        cal.temperature = 1.25

        with tempfile.TemporaryDirectory(prefix='ir04_onnx_e2e_') as tmp_dir:
            tmp = Path(tmp_dir)
            onnx_path = tmp / 'tiny-mlp.onnx'
            export_onnx(model, onnx_path, calibrator=cal)

            clf, load_s, sha256 = load_onnx_classifier(onnx_path, intra_op_num_threads=1)
            self.assertEqual(clf.dim, dims)
            self.assertEqual(clf.kind, 'mlp')
            self.assertEqual(list(clf.labels), labels)
            self.assertEqual(clf.calibrator_method, 'temperature')
            self.assertGreaterEqual(load_s, 0.0)
            self.assertEqual(len(sha256), 64)

            classify_fn = make_onnx_fast_path_classifier(clf, method_ref=f'onnx-distilled:{sha256[:12]}')

            # Enforce I2: reject Level.BLOCK vector
            bad_node = DirtyNode(
                node_id='blk-1',
                text='block text',
                level=Level.SENTENCE.value,
                section_id='sec-0',
            )
            with self.assertRaises(CrossLevelError):
                classify_fn(
                    (bad_node,),
                    {'blk-1': LevelVector(Level.BLOCK, l2_normalize([1.0] * dims))},
                )

            embedder = _FakeSentenceEmbedder(dims=dims)
            result = measure_fast_path_latency(
                target_words=1_200,
                embedder=embedder,
                classifier=None,
                classify_fn=classify_fn,
                lmdb_dir=tmp / 'vectors.lmdb',
                warmup_edits=2,
                timed_edits=5,
                seed=20261215,
                vram_mb_fn=lambda: 1200.5,
            )

        self.assertEqual(len(embedder.calls), 7)
        self.assertEqual(len(result['samples']), 5)
        self.assertNotIn('redundancy_100k', result)
        for sample in result['samples']:
            self.assertEqual(sample['emitted_count'], 1)
            self.assertEqual(sample['visible_count'], 1)
        for flag in default_flags().values():
            self.assertFalse(flag.enabled)

    def test_with_redundancy_scale_stats_and_i2_enforcement(self) -> None:
        from analysis.redundancy import Unit
        from service.vectors import CrossLevelError

        # Direct I2 enforcement on measure_redundancy_scale
        bad_units = [
            Unit('b0', 'sec-0', 0, LevelVector(Level.BLOCK, l2_normalize([1.0, 0.0, 0.0, 0.0]))),
            Unit('b1', 'sec-1', 2, LevelVector(Level.BLOCK, l2_normalize([1.0, 0.0, 0.0, 0.0]))),
        ]
        with self.assertRaises(CrossLevelError):
            measure_redundancy_scale(bad_units, warmup=0, runs=1, threshold=0.85, limit=10)

        # End-to-end --with-redundancy inside measure_fast_path_latency
        embedder = _FakeSentenceEmbedder(dims=16)
        classifier = LinearMoveClassifier(dims=16, seed=42)
        with tempfile.TemporaryDirectory(prefix='ir04_rd01_') as tmp_dir:
            res = measure_fast_path_latency(
                target_words=1_200,
                embedder=embedder,
                classifier=classifier,
                lmdb_dir=Path(tmp_dir) / 'vectors.lmdb',
                warmup_edits=1,
                timed_edits=2,
                seed=20261215,
                with_redundancy=True,
                redundancy_warmup=1,
                redundancy_runs=3,
                redundancy_threshold=0.85,
                redundancy_limit=20,
            )

        self.assertIn('redundancy_100k', res)
        rd = res['redundancy_100k']
        doc = res['document']
        self.assertEqual(rd['n_units'], doc['sentence_count'])
        self.assertEqual(rd['n_sections'], doc['section_count'])
        self.assertEqual(rd['dims'], 16)
        self.assertEqual(rd['n_blocks_512'], math.ceil(doc['sentence_count'] / 512))
        self.assertAlmostEqual(rd['threshold'], 0.85)
        self.assertEqual(rd['limit'], 20)
        self.assertIsInstance(rd['pairs_found'], int)
        self.assertGreaterEqual(rd['pairs_found'], 0)
        self.assertLessEqual(rd['pairs_found'], 20)
        self.assertLessEqual(rd['min_ms'], rd['p50_ms'])
        self.assertLessEqual(rd['p50_ms'], rd['p95_ms'])
        self.assertLessEqual(rd['p95_ms'], rd['max_ms'])

    def test_render_distilled_stack_section_and_cli(self) -> None:
        distilled_payload = {
            'schema_version': 3,
            'stack': 'bge-m3+onnx',
            'device': 'cuda',
            'lease_id': 'lease-distill-77',
            'warmup_edits': 5,
            'timed_edits': 30,
            'seed': 20261215,
            'passes_100ms_target': True,
            'under_100ms_p50': True,
            'under_100ms_p95': True,
            'hardware': {
                'platform': 'Linux-test-x86_64',
                'python': '3.12.3',
                'torch': '2.15.0+cu132',
                'gpu_name': 'Test Accelerator G3090',
                'precision': 'bfloat16 autocast',
                'openblas_num_threads': '4',
                'omp_num_threads': '4',
                'mkl_num_threads': '4',
            },
            'model': {
                'embedder': 'BAAI/bge-m3',
                'embedder_pooling': 'cls',
                'model_dir': '/cache/bge-m3',
                'dims': 1024,
                'max_length': 512,
                'file_sha256s': {'pytorch_model.bin': 'bge_sha_1111'},
                'classifier': 'onnx-distilled',
                'onnx_path': '/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx',
                'onnx_sha256': 'onnx_sha_2222',
                'onnx_threads': 1,
                'model_type': 'mlp',
                'labels': ['background', 'claim', 'evidence', 'method', 'result', 'other'],
                'calibration': 'temperature',
                'classifier_load_seconds': 0.0123,
            },
            'model_load_seconds': {
                'embedder': 4.10,
                'classifier': 0.0123,
                'total': 4.1123,
            },
            'document': {
                'target_words': 100000,
                'word_count': 100013,
                'section_count': 131,
                'block_count': 656,
                'sentence_count': 4302,
                'hierarchy_nodes': 5089,
                'lmdb_entries_before': 4302,
                'lmdb_entries_after': 4337,
                'lmdb_size_bytes_after': 36239972,
                'segcache_entries': 691,
                'prepopulate_mode': 'deterministic_unit_vectors',
                'prepopulate_ms': 14000.0,
            },
            'latency': {
                'segment_ms': {'p50_ms': 5.10, 'p95_ms': 6.90, 'min_ms': 3.50, 'mean_ms': 5.20, 'max_ms': 7.50},
                'embed_ms': {'p50_ms': 25.40, 'p95_ms': 30.10, 'min_ms': 20.10, 'mean_ms': 25.80, 'max_ms': 33.20},
                'embed_lmdb_ms': {'p50_ms': 25.40, 'p95_ms': 30.10, 'min_ms': 20.10, 'mean_ms': 25.80, 'max_ms': 33.20},
                'classify_reconcile_ms': {'p50_ms': 0.55, 'p95_ms': 0.85, 'min_ms': 0.42, 'mean_ms': 0.58, 'max_ms': 1.05},
                'total_ms': {'p50_ms': 31.05, 'p95_ms': 37.85, 'min_ms': 24.02, 'mean_ms': 31.58, 'max_ms': 41.75},
            },
            'resources': {
                'peak_rss_mb': 2450.0,
                'peak_vram_mb': 2180.50,
            },
            'redundancy_100k': {
                'n_units': 4302,
                'n_sections': 131,
                'dims': 1024,
                'n_blocks_512': 9,
                'threshold': 0.85,
                'limit': 50,
                'pairs_found': 50,
                'p50_ms': 84.20,
                'p95_ms': 95.10,
                'min_ms': 78.50,
                'mean_ms': 85.40,
                'max_ms': 98.30,
            },
        }

        section = render_distilled_stack_section(distilled_payload, json_sha256='raw_json_sha_999')
        self.assertIn('100,013', section)
        self.assertIn('seed=20261215', section)
        self.assertIn('zero private corpus text', section)
        self.assertIn('LLM-built', section)
        self.assertIn('expert_count=0', section)
        self.assertIn('$0.00', section)
        self.assertIn('not a gate verdict', section)
        self.assertIn('I6', section)
        self.assertIn('lease-distill-77', section)
        self.assertIn('raw_json_sha_999', section)
        self.assertIn('onnx_sha_2222', section)
        self.assertIn('31.05', section)
        self.assertIn('37.85', section)
        self.assertIn('PASS (< 100 ms)', section)
        self.assertIn('59.91', section)
        self.assertIn('68.00', section)
        self.assertIn('3691.37', section)
        self.assertIn('RD-01', section)
        self.assertIn('4,302', section)
        self.assertIn('84.20', section)
        self.assertIn('95.10', section)

        with tempfile.TemporaryDirectory(prefix='ir04_render_distilled_') as tmp_dir:
            tmp = Path(tmp_dir)
            in_json = tmp / 'distilled.json'
            out_md = tmp / 'distilled.md'
            in_json.write_text(json.dumps(distilled_payload), encoding='utf-8')
            rc = main([
                'render-distilled-section',
                '--input', str(in_json),
                '--out', str(out_md),
                '--lease-id', 'lease-override-88',
            ])
            self.assertEqual(rc, 0)
            written = out_md.read_text(encoding='utf-8')
            self.assertIn('lease-override-88', written)
            self.assertIn('RD-01', written)


class TestModernBertHfStack(unittest.TestCase):
    def test_cli_parser_supports_modernbert_hf_options(self) -> None:
        parser = build_parser()
        ns = parser.parse_args([
            'bench',
            '--device', 'cuda',
            '--embedder', 'bge-m3',
            '--classifier', 'modernbert-hf',
            '--hf-model-dir', '/tmp/hf-model',
            '--max-live-tokens', '1024',
            '--operating-point', 'balanced_10pct',
            '--out', '/tmp/mb_hf.json',
        ])
        self.assertEqual(ns.classifier, 'modernbert-hf')
        self.assertEqual(ns.hf_model_dir, '/tmp/hf-model')
        self.assertEqual(ns.max_live_tokens, 1024)
        self.assertEqual(ns.operating_point, 'balanced_10pct')

        ns_parity = parser.parse_args([
            'parity-check',
            '--hf-model-dir', '/tmp/hf-model',
            '--sections-jsonl', '/tmp/sections.jsonl',
            '--n-sections', '60',
            '--out', '/tmp/parity.json',
        ])
        self.assertEqual(ns_parity.hf_model_dir, '/tmp/hf-model')
        self.assertEqual(ns_parity.n_sections, 60)
        self.assertFalse(ns.compile_modernbert)
        self.assertEqual(ns.compile_mode, 'default')
        self.assertFalse(ns_parity.compile_modernbert)
        self.assertEqual(ns_parity.compile_mode, 'default')

        ns_comp = parser.parse_args([
            'bench',
            '--device', 'cuda',
            '--embedder', 'bge-m3',
            '--classifier', 'modernbert-hf',
            '--compile-modernbert',
            '--compile-mode', 'reduce-overhead',
            '--out', '/tmp/mb_hf_comp.json',
        ])
        self.assertTrue(ns_comp.compile_modernbert)
        self.assertEqual(ns_comp.compile_mode, 'reduce-overhead')

        ns_parity_comp = parser.parse_args([
            'parity-check',
            '--hf-model-dir', '/tmp/hf-model',
            '--compile-modernbert',
            '--compile-mode', 'max-autotune-no-cudagraphs',
            '--out', '/tmp/parity_comp.json',
        ])
        self.assertTrue(ns_parity_comp.compile_modernbert)
        self.assertEqual(ns_parity_comp.compile_mode, 'max-autotune-no-cudagraphs')

        with self.assertRaises(SystemExit):
            parser.parse_args([
                'bench',
                '--device', 'cuda',
                '--compile-mode', 'invalid-mode',
                '--out', '/tmp/bad.json',
            ])

    def test_measure_fast_path_with_modernbert_scorer_and_cached_embedder(self) -> None:
        from analysis.modernbert_fast_path import CachedEmbedder, ModernBertFastPathScorer
        from tests.test_modernbert_fast_path import _FakeModernBertBackend, _write_hf_model_dir

        base_embedder = _FakeSentenceEmbedder(dims=16)
        cached_embedder = CachedEmbedder(base_embedder, model_id='bge-m3-fake', max_entries=16_384)
        backend = _FakeModernBertBackend()

        with tempfile.TemporaryDirectory(prefix='ir04_mb_hf_') as tmp_dir:
            tmp = Path(tmp_dir)
            hf_dir = _write_hf_model_dir(tmp / 'hf')
            scorer = ModernBertFastPathScorer(
                hf_dir,
                backend=backend,
                max_live_tokens=1024,
                warmup_passes=2,
            )
            result = measure_fast_path_latency(
                target_words=1_200,
                embedder=cached_embedder,
                classifier=None,
                modernbert_scorer=scorer,
                lmdb_dir=tmp / 'vectors.lmdb',
                warmup_edits=2,
                timed_edits=5,
                seed=20261215,
                model_id='BAAI/bge-m3',
                model_version='test-rev',
                vram_mb_fn=lambda: 3100.5,
            )

        self.assertIn('modernbert_dirty_ms', result)
        self.assertIn('modernbert_cache_hit_ms', result)
        self.assertIn('modernbert_cache_stats', result)
        self.assertIn('embed_cache_stats', result)
        self.assertGreaterEqual(result['modernbert_cache_stats']['hits'], 5)
        self.assertGreaterEqual(result['embed_cache_stats']['misses'], 7)
        self.assertEqual(len(result['samples']), 5)
        for sample in result['samples']:
            self.assertIn('modernbert_dirty_ms', sample)
            self.assertIn('cache_hit_ms', sample)
            self.assertEqual(sample['emitted_count'], 1)
            self.assertEqual(sample['visible_count'], 1)
        for flag in default_flags().values():
            self.assertFalse(flag.enabled)

    def test_render_modernbert_hf_section_dynamic_fields(self) -> None:
        from experiments.bench_fast_path_100k import render_modernbert_hf_section

        bench_payload = {
            'schema_version': 4,
            'stack': 'bge-m3+modernbert-hf',
            'device': 'cuda',
            'lease_id': 'lease-mb-01',
            'warmup_edits': 5,
            'timed_edits': 30,
            'seed': 20261215,
            'passes_100ms_target': True,
            'under_100ms_p50': True,
            'under_100ms_p95': True,
            'hardware': {
                'platform': 'Linux-test-x86_64',
                'python': '3.12.3',
                'torch': '2.15.0+cu132',
                'gpu_name': 'Test RTX 3090',
                'precision': 'bfloat16',
                'openblas_num_threads': '4',
                'omp_num_threads': '4',
                'mkl_num_threads': '4',
            },
            'model': {
                'embedder': 'BAAI/bge-m3',
                'embedder_pooling': 'cls',
                'dims': 1024,
                'max_length': 512,
                'classifier': 'modernbert-hf',
                'model_version': 'hf:strict_5pct:d191=1:abcdef0123456789',
                'operating_point': 'strict_5pct',
                'role_accept_tau': 0.8871,
                'max_live_tokens': 1024,
                'd191_overrides': {'states_own_conclusion': 0.5},
            },
            'model_load_seconds': {'embedder': 3.2, 'classifier': 2.1, 'total': 5.3},
            'document': {
                'target_words': 100000,
                'word_count': 100013,
                'section_count': 131,
                'block_count': 656,
                'sentence_count': 4302,
                'lmdb_entries_before': 4302,
                'lmdb_entries_after': 4337,
                'lmdb_size_bytes_after': 36239972,
            },
            'latency': {
                'segment_ms': {'p50_ms': 4.9, 'p95_ms': 6.5, 'min_ms': 3.5, 'mean_ms': 5.0, 'max_ms': 7.0},
                'embed_ms': {'p50_ms': 19.5, 'p95_ms': 22.0, 'min_ms': 18.0, 'mean_ms': 19.8, 'max_ms': 24.0},
                'embed_lmdb_ms': {'p50_ms': 19.5, 'p95_ms': 22.0, 'min_ms': 18.0, 'mean_ms': 19.8, 'max_ms': 24.0},
                'classify_reconcile_ms': {'p50_ms': 21.0, 'p95_ms': 28.0, 'min_ms': 18.0, 'mean_ms': 22.0, 'max_ms': 30.0},
                'total_ms': {'p50_ms': 45.4, 'p95_ms': 56.5, 'min_ms': 40.0, 'mean_ms': 46.8, 'max_ms': 61.0},
            },
            'modernbert_dirty_ms': {'p50_ms': 20.5, 'p95_ms': 27.5, 'min_ms': 17.5, 'mean_ms': 21.5, 'max_ms': 29.5},
            'modernbert_cache_hit_ms': {'p50_ms': 0.03, 'p95_ms': 0.05, 'min_ms': 0.02, 'mean_ms': 0.03, 'max_ms': 0.08},
            'modernbert_cache_stats': {'hits': 35, 'misses': 35, 'size': 35, 'max_sections': 512},
            'embed_cache_stats': {'hits': 150, 'misses': 35, 'embed_calls': 35, 'size': 185, 'max_entries': 16384},
            'resources': {'peak_rss_mb': 3800.0, 'peak_vram_mb': 3120.5},
        }
        parity_payload = {
            'lease_id': 'lease-mb-01',
            'n_sections': 60,
            'n_sentences': 1567,
            'bf16_role_parity': 1.0,
            'bf16_mark_parity': 1.0,
            'bf16_max_role_prob_diff': 0.0,
            'bf16_max_mark_prob_diff': 0.0,
            'bf16_vs_fp32_top1_role_parity': 0.9981,
            'passes_parity_gates': True,
        }
        md = render_modernbert_hf_section(
            bench_payload,
            parity_data=parity_payload,
            json_sha256='mb_sha_999',
        )
        self.assertIn('lease-mb-01', md)
        self.assertIn('mb_sha_999', md)
        self.assertIn('3120.50', md)
        self.assertIn('45.40', md)
        self.assertIn('56.50', md)
        self.assertIn('100.00%', md)
        self.assertIn('99.81%', md)
        self.assertIn('expert_count = 0', md)
        self.assertIn('$0.00', md)


class TestLiveHttpWorkbenchBench(unittest.TestCase):
    def test_cli_parser_supports_live_http_options(self) -> None:
        parser = build_parser()
        ns = parser.parse_args([
            'live-http',
            '--device', 'cuda',
            '--hf-model-dir', '/tmp/hf-model',
            '--max-live-tokens', '1024',
            '--operating-point', 'strict_5pct',
            '--target-words', '100000',
            '--warmup', '5',
            '--edits', '30',
            '--seed', '20261215',
            '--lease-id', 'lease-live-1',
            '--out', '/tmp/live_http.json',
        ])
        self.assertEqual(ns.command, 'live-http')
        self.assertEqual(ns.device, 'cuda')
        self.assertEqual(ns.hf_model_dir, '/tmp/hf-model')
        self.assertEqual(ns.max_live_tokens, 1024)
        self.assertEqual(ns.operating_point, 'strict_5pct')
        self.assertEqual(ns.target_words, 100000)
        self.assertEqual(ns.warmup, 5)
        self.assertEqual(ns.edits, 30)
        self.assertEqual(ns.seed, 20261215)
        self.assertEqual(ns.lease_id, 'lease-live-1')
        self.assertEqual(ns.out, '/tmp/live_http.json')

        ns_render = parser.parse_args([
            'render-live-http-section',
            '--input', '/tmp/live_http.json',
            '--lease-id', 'lease-override',
        ])
        self.assertEqual(ns_render.command, 'render-live-http-section')
        self.assertEqual(ns_render.input, '/tmp/live_http.json')
        self.assertEqual(ns_render.lease_id, 'lease-override')

    def test_live_http_refuses_tracked_output_path_before_starting_server(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tracked_out = repo_root / 'experiments' / 'illegal_live_http.json'
        with self.assertRaises(ValueError):
            main([
                'live-http',
                '--device', 'cpu',
                '--hf-model-dir', '/nonexistent/hf',
                '--out', str(tracked_out),
            ])

    def test_measure_live_http_latency_end_to_end_loopback_and_invariants(self) -> None:
        import socket
        import threading
        from datetime import datetime, timezone
        from analysis.signals import Signal
        from experiments.bench_fast_path_100k import measure_live_http_latency
        from service.live_analysis_server import build_live_analysis_service

        stub_embedder = _FakeSentenceEmbedder(dims=16)
        sent_batch_sizes: list[int] = []
        server_ports: list[int] = []

        def _stub_embed_fn(nodes: tuple) -> list[list[float]]:
            sent_batch_sizes.append(len(nodes))
            return [list(stub_embedder.embed_sentence(n.text).values) for n in nodes]

        def _stub_classify_fn(nodes: tuple, embeddings: object) -> tuple[Signal, ...]:
            del embeddings
            now = datetime.now(timezone.utc).isoformat()
            return tuple(
                Signal(
                    node_id=n.node_id,
                    level=Level.SENTENCE.value,
                    kind='move',
                    value='claim',
                    confidence=0.82,
                    method_ref='stub-modernbert-hf',
                    layer='provisional',
                    computed_at=now,
                )
                for n in nodes
            )

        def _stub_marks_fn(nodes: tuple, embeddings: object) -> tuple[dict[str, object], ...]:
            del embeddings
            now = datetime.now(timezone.utc).isoformat()
            return tuple(
                {
                    'node_id': n.node_id,
                    'level': Level.SENTENCE.value,
                    'kind': 'mark',
                    'value': {'mark': 'hedged', 'present': True, 'prob': 0.71, 'threshold': 0.50},
                    'confidence': 0.71,
                    'method_ref': 'stub-modernbert-hf',
                    'layer': 'provisional',
                    'computed_at': now,
                }
                for n in nodes[:2]
            )

        def _service_factory() -> tuple:
            svc, handler = build_live_analysis_service(
                embedder='hash-stub',
                device='cpu',
                host='127.0.0.1',
                port=0,
                enforce_gates=True,
                embed_fn=_stub_embed_fn,
                classify_fn=_stub_classify_fn,
                enable_marks=True,
                marks_fn=_stub_marks_fn,
                max_batch=256,
            )
            return svc, handler

        threads_before = {t.ident for t in threading.enumerate()}
        result = measure_live_http_latency(
            target_words=1_500,
            warmup_edits=2,
            timed_edits=5,
            seed=20261215,
            service_factory=_service_factory,
            vram_mb_fn=lambda: 2950.25,
            on_server_started=lambda host, port: server_ports.append(port),
        )
        threads_after = {t.ident for t in threading.enumerate()}
        self.assertEqual(threads_after - threads_before, set())

        # Ephemeral server socket must be closed after exit
        self.assertEqual(len(server_ports), 1)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.settimeout(0.5)
            self.assertNotEqual(probe_sock.connect_ex(('127.0.0.1', server_ports[0])), 0)

        # Contract fields
        self.assertEqual(result['http_status_ok_count'], 5)
        self.assertEqual(result['error_count'], 0)
        self.assertGreater(result['signals_returned_total'], 0)
        self.assertIsInstance(result['passes_100ms_target'], bool)
        self.assertEqual(result['peak_vram_mb'], 2950.25)
        self.assertGreater(result['peak_rss_mb'], 0.0)

        # Only dirty section items sent per request (never the full document)
        doc_sentence_count = result['document']['sentence_count']
        self.assertGreater(doc_sentence_count, 50)
        for sample in result['samples']:
            self.assertEqual(sample['http_status'], 200)
            self.assertLess(sample['items_sent'], doc_sentence_count)
            self.assertGreater(sample['items_sent'], 0)
            self.assertGreaterEqual(sample['e2e_http_ms'], 0.0)

        e2e = result['e2e_http_ms']
        self.assertLessEqual(e2e['min_ms'], e2e['p50_ms'])
        self.assertLessEqual(e2e['p50_ms'], e2e['p95_ms'])
        self.assertLessEqual(e2e['p95_ms'], e2e['max_ms'])
        self.assertEqual(result['passes_100ms_target'], e2e['p95_ms'] < 100.0)

        self.assertIn('http_overhead_ms', result)
        self.assertIn('server_batch_ms', result)
        self.assertIn('baseline_a830_comparison', result)

        inv = result['invariants']
        self.assertTrue(inv['i2_sentence_only'])
        self.assertTrue(inv['i4_signals_valid'])
        self.assertTrue(inv['i6_enforce_gates_verified'])
        self.assertTrue(inv['i6_default_flags_untouched'])
        self.assertTrue(inv['i8_no_aggregate_keys'])
        self.assertTrue(inv['i9_loopback_only'])

        # I6: default_flags() remain untouched
        for flag in default_flags().values():
            self.assertFalse(flag.enabled)

    def test_measure_live_http_latency_clean_shutdown_on_error(self) -> None:
        import socket
        import threading
        from experiments.bench_fast_path_100k import measure_live_http_latency
        from service.live_analysis_server import build_live_analysis_service

        server_ports: list[int] = []

        def _failing_classify_fn(nodes: tuple, embeddings: object) -> tuple:
            del nodes, embeddings
            raise RuntimeError('injected classifier failure')

        def _service_factory() -> tuple:
            return build_live_analysis_service(
                embedder='hash-stub',
                device='cpu',
                host='127.0.0.1',
                port=0,
                enforce_gates=True,
                classify_fn=_failing_classify_fn,
                max_batch=256,
            )

        threads_before = {t.ident for t in threading.enumerate()}
        with self.assertRaises(RuntimeError):
            measure_live_http_latency(
                target_words=800,
                warmup_edits=1,
                timed_edits=2,
                seed=20261215,
                service_factory=_service_factory,
                on_server_started=lambda host, port: server_ports.append(port),
            )
        threads_after = {t.ident for t in threading.enumerate()}
        self.assertEqual(threads_after - threads_before, set())
        self.assertEqual(len(server_ports), 1)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.settimeout(0.5)
            self.assertNotEqual(probe_sock.connect_ex(('127.0.0.1', server_ports[0])), 0)

    def test_live_http_i9_zero_top_level_torch_transformers_import(self) -> None:
        code = (
            'import sys, experiments.bench_fast_path_100k; '
            'assert "torch" not in sys.modules and "transformers" not in sys.modules'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_render_live_http_section_formatting_and_basis(self) -> None:
        from experiments.bench_fast_path_100k import render_live_http_section

        record = {
            'schema_version': 5,
            'mode': 'live-http',
            'stack': 'live-http:bge-m3+modernbert-hf',
            'device': 'cuda',
            'lease_id': 'lease-live-http-42',
            'warmup_edits': 5,
            'timed_edits': 30,
            'seed': 20261215,
            'passes_100ms_target': True,
            'under_100ms_p50': True,
            'under_100ms_p95': True,
            'http_status_ok_count': 30,
            'error_count': 0,
            'signals_returned_total': 180,
            'peak_vram_mb': 3012.40,
            'peak_rss_mb': 3456.78,
            'hardware': {
                'platform': 'Linux-test-x86_64',
                'python': '3.12.3',
                'torch': '2.11.0+cu128',
                'gpu_name': 'NVIDIA GeForce RTX 3090',
                'precision': 'bfloat16',
                'openblas_num_threads': '4',
                'omp_num_threads': '4',
                'mkl_num_threads': '4',
            },
            'model': {
                'embedder': 'BAAI/bge-m3',
                'classifier': 'modernbert-hf',
                'model_version': 'hf:strict_5pct:d191=1:abcdef0123456789',
                'operating_point': 'strict_5pct',
                'max_live_tokens': 1024,
            },
            'document': {
                'target_words': 100000,
                'word_count': 100013,
                'section_count': 131,
                'block_count': 656,
                'sentence_count': 4302,
                'dirty_section_sentences_mean': 32.8,
            },
            'e2e_http_ms': {
                'p50_ms': 76.10,
                'p95_ms': 94.50,
                'min_ms': 68.20,
                'mean_ms': 78.40,
                'max_ms': 98.90,
            },
            'server_batch_ms': {
                'p50_ms': 74.80,
                'p95_ms': 93.10,
                'min_ms': 67.00,
                'mean_ms': 77.00,
                'max_ms': 97.40,
            },
            'http_overhead_ms': {
                'p50_ms': 1.30,
                'p95_ms': 1.90,
                'min_ms': 0.80,
                'mean_ms': 1.40,
                'max_ms': 2.20,
            },
            'segment_dirty_ms': {
                'p50_ms': 5.10,
                'p95_ms': 7.20,
                'min_ms': 3.40,
                'mean_ms': 5.20,
                'max_ms': 8.10,
            },
            'baseline_a830_comparison': {
                'a830_p50_ms': 74.42,
                'a830_p95_ms': 92.23,
                'delta_p50_ms': 1.68,
                'delta_p95_ms': 2.27,
            },
            'invariants': {
                'i2_sentence_only': True,
                'i4_signals_valid': True,
                'i6_enforce_gates_verified': True,
                'i6_default_flags_untouched': True,
                'i8_no_aggregate_keys': True,
                'i9_loopback_only': True,
            },
            'resources': {
                'peak_rss_mb': 3456.78,
                'peak_vram_mb': 3012.40,
            },
        }
        md = render_live_http_section(record, json_sha256='live_http_sha_999')
        self.assertIn('LLM-built / synthetic 100k-word scale verification (provisional)', md)
        self.assertIn('expert_count = 0', md)
        self.assertIn('$0.00', md)
        self.assertIn('I9', md)
        self.assertIn('not a gate verdict', md)
        self.assertIn('lease-live-http-42', md)
        self.assertIn('live_http_sha_999', md)
        self.assertIn('76.10', md)
        self.assertIn('94.50', md)
        self.assertIn('1.30', md)
        self.assertIn('74.42', md)
        self.assertIn('92.23', md)
        self.assertIn('3012.40', md)
        self.assertIn('PASS (< 100 ms)', md)
        self.assertIn('180', md)


if __name__ == '__main__':
    unittest.main()
