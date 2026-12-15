"""SV-02 startup tests: ONNX Runtime CPU/GPU provider resolution, warm start, and real-model probe.

Unit tests run completely offline with fake onnxruntime/tokenizers modules or injected sessions.
RealOnnxStartupTests runs against EMBED_WRITE_MODEL_DIR when model.onnx and tokenizer.json exist.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from service.candidates import (
    CANDIDATES,
    CPU_PROVIDER,
    DEVICES,
    GPU_PROVIDERS,
    CandidateModel,
    OnnxEmbedder,
    ProviderPlan,
    WarmStartResult,
    resolve_providers,
)
from service.embedder import EmbedderError
from service.vectors import Level, LevelVector


MODEL_DIR = os.environ.get('EMBED_WRITE_MODEL_DIR', '')
HAVE_MODEL = (
    bool(MODEL_DIR)
    and os.path.isfile(os.path.join(MODEL_DIR, 'model.onnx'))
    and os.path.isfile(os.path.join(MODEL_DIR, 'tokenizer.json'))
)


def _tiny_candidate(dims: int = 2) -> CandidateModel:
    return CandidateModel(
        'fake/startup-model',
        'rev1',
        dims,
        (dims,),
        8,
        'cls',
        '',
        '',
    )


class _Encoding:
    def __init__(self, ids: list[int]):
        self.ids = ids
        self.attention_mask = [1] * len(ids)


class _FakeTokenizer:
    def __init__(self):
        self.calls: list[list[str]] = []

    def encode_batch(self, texts):
        self.calls.append(list(texts))
        return [_Encoding([ord(c) for c in text]) for text in texts]


class _FakeInput:
    def __init__(self, name: str):
        self.name = name


class _FakeInjectedSession:
    def __init__(self, providers: list[str] | None = None):
        self.run_count = 0
        self._providers = providers

    def run(self, output_names, feeds):
        self.run_count += 1
        hidden = [
            [[float(tok), 1.0] for tok in row]
            for row in feeds['input_ids']
        ]
        return [hidden]

    def get_providers(self):
        return list(self._providers)


class _FakeBareSession:
    def __init__(self):
        self.run_count = 0

    def run(self, output_names, feeds):
        self.run_count += 1
        hidden = [
            [[float(tok), 1.0] for tok in row]
            for row in feeds['input_ids']
        ]
        return [hidden]


def _make_fake_modules(available_providers: list[str], active_providers: list[str] | None = None):
    """Build fake onnxruntime, tokenizers, and numpy modules for offline startup tests."""
    recorded = {
        'session_calls': [],
        'run_count': 0,
        'tokenizer_paths': [],
    }

    class FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None

    class FakeInferenceSession:
        def __init__(self, path, **kwargs):
            recorded['session_calls'].append({'path': path, 'kwargs': dict(kwargs)})
            self._providers = (
                list(active_providers)
                if active_providers is not None
                else list(kwargs.get('providers', []))
            )

        def get_inputs(self):
            return [_FakeInput('input_ids'), _FakeInput('attention_mask')]

        def get_providers(self):
            return list(self._providers)

        def run(self, output_names, feeds):
            recorded['run_count'] += 1
            rows = feeds['input_ids']
            hidden = [
                [[float(tok), 1.0] for tok in row]
                for row in rows
            ]
            return [hidden]

    fake_ort = types.ModuleType('onnxruntime')
    fake_ort.get_available_providers = lambda: list(available_providers)
    fake_ort.SessionOptions = FakeSessionOptions
    fake_ort.InferenceSession = FakeInferenceSession

    class FakeTokenizerCls:
        @staticmethod
        def from_file(path):
            recorded['tokenizer_paths'].append(path)
            return _FakeTokenizer()

    fake_tok = types.ModuleType('tokenizers')
    fake_tok.Tokenizer = FakeTokenizerCls

    fake_np = types.ModuleType('numpy')
    fake_np.int64 = int
    fake_np.asarray = lambda v, dtype=None: v
    fake_np.zeros_like = lambda v: [[0 for _ in row] for row in v]

    return fake_ort, fake_tok, fake_np, recorded


class ResolveProvidersTests(unittest.TestCase):
    def test_constants_and_plan_frozen(self):
        self.assertEqual(DEVICES, ('cpu', 'gpu', 'auto'))
        self.assertEqual(CPU_PROVIDER, 'CPUExecutionProvider')
        self.assertEqual(
            GPU_PROVIDERS,
            (
                'CUDAExecutionProvider',
                'ROCMExecutionProvider',
                'CoreMLExecutionProvider',
                'DmlExecutionProvider',
            ),
        )
        plan = resolve_providers('cpu', [CPU_PROVIDER])
        self.assertIsInstance(plan, ProviderPlan)
        with self.assertRaises(Exception):
            plan.fell_back_to_cpu = True

    def test_cpu_device(self):
        plan = resolve_providers('cpu', ['AzureExecutionProvider', CPU_PROVIDER])
        self.assertEqual(plan.device_requested, 'cpu')
        self.assertEqual(plan.providers, (CPU_PROVIDER,))
        self.assertEqual(plan.available_providers, ('AzureExecutionProvider', CPU_PROVIDER))
        self.assertFalse(plan.fell_back_to_cpu)
        self.assertIsNone(plan.fallback_reason)

        with self.assertRaisesRegex(EmbedderError, CPU_PROVIDER):
            resolve_providers('cpu', ['CUDAExecutionProvider'])

    def test_gpu_device_priority_and_fallback(self):
        for gpu in GPU_PROVIDERS:
            with self.subTest(gpu=gpu):
                plan = resolve_providers('gpu', [CPU_PROVIDER, gpu])
                self.assertEqual(plan.providers, (gpu,))
                self.assertFalse(plan.fell_back_to_cpu)
                self.assertIsNone(plan.fallback_reason)

        # Priority order follows GPU_PROVIDERS regardless of available order.
        plan = resolve_providers('gpu', ['DmlExecutionProvider', 'CUDAExecutionProvider', CPU_PROVIDER])
        self.assertEqual(plan.providers, ('CUDAExecutionProvider', 'DmlExecutionProvider'))
        self.assertFalse(plan.fell_back_to_cpu)

        # Fail closed by default when no GPU provider is available.
        with self.assertRaisesRegex(EmbedderError, 'CPUExecutionProvider'):
            resolve_providers('gpu', ['AzureExecutionProvider', CPU_PROVIDER])

        # Explicit fallback_to_cpu=True falls back cleanly to CPU.
        fb = resolve_providers('gpu', ['AzureExecutionProvider', CPU_PROVIDER], fallback_to_cpu=True)
        self.assertEqual(fb.providers, (CPU_PROVIDER,))
        self.assertTrue(fb.fell_back_to_cpu)
        self.assertTrue(fb.fallback_reason)

        # Fallback requested but CPU unavailable still fails closed.
        with self.assertRaises(EmbedderError):
            resolve_providers('gpu', ['AzureExecutionProvider'], fallback_to_cpu=True)

    def test_auto_device(self):
        # GPU + CPU available -> GPU first, CPU fallback in ORT provider list.
        plan = resolve_providers('auto', [CPU_PROVIDER, 'CUDAExecutionProvider'])
        self.assertEqual(plan.providers, ('CUDAExecutionProvider', CPU_PROVIDER))
        self.assertFalse(plan.fell_back_to_cpu)
        self.assertIsNone(plan.fallback_reason)

        # GPU only (no CPU in available) -> GPU only.
        gpu_only = resolve_providers('auto', ['ROCMExecutionProvider'])
        self.assertEqual(gpu_only.providers, ('ROCMExecutionProvider',))
        self.assertFalse(gpu_only.fell_back_to_cpu)

        # CPU only -> falls back to CPU by default.
        cpu_only = resolve_providers('auto', ['AzureExecutionProvider', CPU_PROVIDER])
        self.assertEqual(cpu_only.providers, (CPU_PROVIDER,))
        self.assertTrue(cpu_only.fell_back_to_cpu)
        self.assertEqual(cpu_only.fallback_reason, 'no GPU execution provider available')

        # CPU only with fallback_to_cpu=False -> fail closed.
        with self.assertRaises(EmbedderError):
            resolve_providers('auto', [CPU_PROVIDER], fallback_to_cpu=False)

        # Neither GPU nor CPU available -> fail closed.
        with self.assertRaises(EmbedderError):
            resolve_providers('auto', ['AzureExecutionProvider'])

    def test_explicit_providers_override(self):
        # Available in requested order.
        plan = resolve_providers(
            'cpu',
            ['CUDAExecutionProvider', CPU_PROVIDER],
            providers=[CPU_PROVIDER, 'CUDAExecutionProvider'],
        )
        self.assertEqual(plan.providers, (CPU_PROVIDER, 'CUDAExecutionProvider'))
        self.assertFalse(plan.fell_back_to_cpu)
        self.assertIsNone(plan.fallback_reason)

        # Partial intersection keeps available subset in requested order.
        partial = resolve_providers(
            'gpu',
            ['CUDAExecutionProvider', CPU_PROVIDER],
            providers=['ROCMExecutionProvider', 'CUDAExecutionProvider'],
        )
        self.assertEqual(partial.providers, ('CUDAExecutionProvider',))
        self.assertFalse(partial.fell_back_to_cpu)

        # Unavailable + fail closed.
        with self.assertRaisesRegex(EmbedderError, 'CUDAExecutionProvider'):
            resolve_providers(
                'gpu',
                [CPU_PROVIDER],
                providers=['CUDAExecutionProvider'],
            )

        # Unavailable + fallback_to_cpu=True.
        fb = resolve_providers(
            'gpu',
            [CPU_PROVIDER],
            providers=['CUDAExecutionProvider'],
            fallback_to_cpu=True,
        )
        self.assertEqual(fb.providers, (CPU_PROVIDER,))
        self.assertTrue(fb.fell_back_to_cpu)
        self.assertTrue(fb.fallback_reason)

    def test_validation_errors(self):
        with self.assertRaises(EmbedderError):
            resolve_providers('tpu', [CPU_PROVIDER])
        with self.assertRaises(EmbedderError):
            resolve_providers('cpu', [CPU_PROVIDER], providers=[])
        with self.assertRaises(EmbedderError):
            resolve_providers('cpu', [CPU_PROVIDER], providers=[''])
        with self.assertRaises(EmbedderError):
            resolve_providers('cpu', [CPU_PROVIDER], providers='CPUExecutionProvider')
        with self.assertRaises(EmbedderError):
            resolve_providers('cpu', [CPU_PROVIDER], providers=[123])  # type: ignore[list-item]


class OnnxEmbedderStartupTests(unittest.TestCase):
    def _create_dummy_model_dir(self, tmpdir: str) -> str:
        open(os.path.join(tmpdir, 'model.onnx'), 'wb').close()
        open(os.path.join(tmpdir, 'tokenizer.json'), 'wb').close()
        return tmpdir

    def test_init_validation(self):
        with self.assertRaises(EmbedderError):
            OnnxEmbedder(_tiny_candidate(), '/tmp', device='invalid')
        with self.assertRaises(EmbedderError):
            OnnxEmbedder(_tiny_candidate(), '/tmp', providers=[])
        with self.assertRaises(EmbedderError):
            OnnxEmbedder(_tiny_candidate(), '/tmp', intra_op_num_threads=0)
        with self.assertRaises(EmbedderError):
            OnnxEmbedder(_tiny_candidate(), '/tmp', intra_op_num_threads=True)
        with self.assertRaises(EmbedderError):
            OnnxEmbedder(_tiny_candidate(), '/tmp', inter_op_num_threads=-1)
        with self.assertRaises(EmbedderError):
            OnnxEmbedder(_tiny_candidate(), '/tmp', inter_op_num_threads=False)

    def test_cpu_startup_and_idempotent_warm_start(self):
        fake_ort, fake_tok, fake_np, recorded = _make_fake_modules(
            ['AzureExecutionProvider', CPU_PROVIDER]
        )
        with tempfile.TemporaryDirectory() as d:
            self._create_dummy_model_dir(d)
            e = OnnxEmbedder(
                _tiny_candidate(),
                d,
                device='cpu',
                intra_op_num_threads=2,
                inter_op_num_threads=1,
            )
            self.assertFalse(e.is_warm)
            self.assertEqual(e.active_providers, ())
            self.assertIsNone(e.provider_plan)

            with mock.patch.dict(
                sys.modules,
                {'onnxruntime': fake_ort, 'tokenizers': fake_tok, 'numpy': fake_np},
            ):
                first = e.warm_start()
                self.assertIsInstance(first, WarmStartResult)
                self.assertEqual(first.model_id, 'fake/startup-model')
                self.assertEqual(first.model_version, 'rev1')
                self.assertEqual(first.device_requested, 'cpu')
                self.assertEqual(first.active_providers, (CPU_PROVIDER,))
                self.assertFalse(first.fell_back_to_cpu)
                self.assertIsNone(first.fallback_reason)
                self.assertGreaterEqual(first.load_ms, 0.0)
                self.assertGreaterEqual(first.warmup_ms, 0.0)
                self.assertFalse(first.already_warm)
                self.assertTrue(e.is_warm)
                self.assertEqual(e.active_providers, (CPU_PROVIDER,))
                self.assertIsNotNone(e.provider_plan)

                # Verify SessionOptions thread caps and providers passed to InferenceSession.
                self.assertEqual(len(recorded['session_calls']), 1)
                kwargs = recorded['session_calls'][0]['kwargs']
                self.assertEqual(kwargs['providers'], [CPU_PROVIDER])
                self.assertIn('sess_options', kwargs)
                self.assertEqual(kwargs['sess_options'].intra_op_num_threads, 2)
                self.assertEqual(kwargs['sess_options'].inter_op_num_threads, 1)
                self.assertEqual(recorded['run_count'], 1)

                # Second warm_start is idempotent: no reload, no extra inference.
                second = e.warm_start()
                self.assertTrue(second.already_warm)
                self.assertEqual(second.load_ms, 0.0)
                self.assertEqual(second.warmup_ms, 0.0)
                self.assertEqual(second.active_providers, (CPU_PROVIDER,))
                self.assertEqual(len(recorded['session_calls']), 1)
                self.assertEqual(recorded['run_count'], 1)

    def test_gpu_startup_simulated_cuda(self):
        fake_ort, fake_tok, fake_np, recorded = _make_fake_modules(
            ['CUDAExecutionProvider', CPU_PROVIDER],
            active_providers=['CUDAExecutionProvider'],
        )
        with tempfile.TemporaryDirectory() as d:
            self._create_dummy_model_dir(d)
            e = OnnxEmbedder(_tiny_candidate(), d, device='gpu')
            with mock.patch.dict(
                sys.modules,
                {'onnxruntime': fake_ort, 'tokenizers': fake_tok, 'numpy': fake_np},
            ):
                res = e.warm_start()
                self.assertEqual(res.device_requested, 'gpu')
                self.assertEqual(res.active_providers, ('CUDAExecutionProvider',))
                self.assertFalse(res.fell_back_to_cpu)
                self.assertIsNone(res.fallback_reason)
                self.assertFalse(res.already_warm)
                self.assertEqual(e.active_providers, ('CUDAExecutionProvider',))

                kwargs = recorded['session_calls'][0]['kwargs']
                self.assertEqual(kwargs['providers'], ['CUDAExecutionProvider'])
                self.assertNotIn('sess_options', kwargs)

    def test_warm_start_validation(self):
        e = OnnxEmbedder(
            _tiny_candidate(),
            '/nonexistent',
            session=_FakeBareSession(),
            tokenizer=_FakeTokenizer(),
        )
        with self.assertRaises(EmbedderError):
            e.warm_start('')
        with self.assertRaises(EmbedderError):
            e.warm_start('   ')
        with self.assertRaises((TypeError, EmbedderError)):
            e.warm_start('probe', level='sentence')  # type: ignore[arg-type]

    def test_backward_compat_defaults_and_injected_session(self):
        # Default device is 'cpu'.
        e_default = OnnxEmbedder(_tiny_candidate(), '/nonexistent')
        self.assertEqual(e_default.device, 'cpu')

        # Injected session with get_providers() does not import onnxruntime.
        sess = _FakeInjectedSession(providers=['CUDAExecutionProvider'])
        tok = _FakeTokenizer()
        e_inj = OnnxEmbedder(_tiny_candidate(), '/nonexistent', session=sess, tokenizer=tok)
        self.assertEqual(e_inj.active_providers, ('CUDAExecutionProvider',))
        with mock.patch.dict(sys.modules, {'onnxruntime': None, 'tokenizers': None}):
            res = e_inj.warm_start()
            self.assertEqual(res.active_providers, ('CUDAExecutionProvider',))
            self.assertFalse(res.already_warm)
            self.assertEqual(sess.run_count, 1)
            res2 = e_inj.warm_start()
            self.assertTrue(res2.already_warm)
            self.assertEqual(sess.run_count, 1)

        # Injected session without get_providers() reports ('injected',).
        bare = _FakeBareSession()
        e_bare = OnnxEmbedder(_tiny_candidate(), '/nonexistent', session=bare, tokenizer=_FakeTokenizer())
        self.assertEqual(e_bare.active_providers, ('injected',))
        with mock.patch.dict(sys.modules, {'onnxruntime': None, 'tokenizers': None}):
            res = e_bare.warm_start()
            self.assertEqual(res.active_providers, ('injected',))

    def test_import_remains_stdlib_only(self):
        code = (
            'import sys, service.candidates; '
            'bad = [m for m in ("onnxruntime", "tokenizers", "numpy") if m in sys.modules]; '
            'sys.exit(len(bad))'
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertEqual(subprocess.run([sys.executable, '-c', code], cwd=root).returncode, 0)


@unittest.skipUnless(
    HAVE_MODEL,
    'EMBED_WRITE_MODEL_DIR does not hold model.onnx and tokenizer.json',
)
class RealOnnxStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bge = {c.model_id: c for c in CANDIDATES}['BAAI/bge-m3']

    def test_cpu_warm_start_and_embed(self):
        e = OnnxEmbedder(self.bge, MODEL_DIR, device='cpu', intra_op_num_threads=2)
        first = e.warm_start()
        self.assertIn(CPU_PROVIDER, first.active_providers)
        self.assertFalse(first.fell_back_to_cpu)
        self.assertIsNone(first.fallback_reason)
        self.assertFalse(first.already_warm)
        self.assertGreaterEqual(first.load_ms, 0.0)
        self.assertGreaterEqual(first.warmup_ms, 0.0)

        second = e.warm_start()
        self.assertTrue(second.already_warm)
        self.assertEqual(second.load_ms, 0.0)
        self.assertEqual(second.warmup_ms, 0.0)

        vecs = e.embed(['The local ONNX startup probe succeeded.'], Level.SENTENCE)
        self.assertEqual(len(vecs), 1)
        self.assertIsInstance(vecs[0], LevelVector)
        self.assertEqual(len(vecs[0].values), 1024)
        norm = math.sqrt(math.fsum(x * x for x in vecs[0].values))
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_auto_warm_start(self):
        e = OnnxEmbedder(self.bge, MODEL_DIR, device='auto', intra_op_num_threads=2)
        res = e.warm_start()
        self.assertEqual(res.device_requested, 'auto')
        self.assertTrue(res.active_providers)
        self.assertFalse(res.already_warm)
        self.assertTrue(e.is_warm)

    def test_gpu_path_matches_host_providers(self):
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        has_gpu = any(p in avail for p in GPU_PROVIDERS)
        if not has_gpu:
            e_strict = OnnxEmbedder(
                self.bge,
                MODEL_DIR,
                device='gpu',
                fallback_to_cpu=False,
                intra_op_num_threads=2,
            )
            with self.assertRaises(EmbedderError):
                e_strict.warm_start()

            e_fb = OnnxEmbedder(
                self.bge,
                MODEL_DIR,
                device='gpu',
                fallback_to_cpu=True,
                intra_op_num_threads=2,
            )
            res = e_fb.warm_start()
            self.assertTrue(res.fell_back_to_cpu)
            self.assertIn(CPU_PROVIDER, res.active_providers)
        else:
            e_gpu = OnnxEmbedder(self.bge, MODEL_DIR, device='gpu', fallback_to_cpu=False)
            res = e_gpu.warm_start()
            self.assertFalse(res.fell_back_to_cpu)
            self.assertTrue(any(p in GPU_PROVIDERS for p in res.active_providers))


if __name__ == '__main__':
    unittest.main()
