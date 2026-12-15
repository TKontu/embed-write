"""MV-60: tests for experiments/move_tagger_serve.py on invented data (no corpus text, no stored labels)."""
import hashlib
import http.server
import importlib.util
import json
from pathlib import Path
import re
import socketserver
import tempfile
import threading
import unittest

import numpy as np

from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from experiments import closed_labelling as cl
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from tests.test_move_tagger_multi import FakeEngine, invented_config, invented_dataset

HAS_TORCH = importlib.util.find_spec('torch') is not None


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def _write_jsonl(path, rows):
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def _make_fake_run(root, *, arms=None, seeds=None, replacement_seeds=None,
                   stall_seeds=None, nonfinite_seeds=None, max_replacements=None,
                   active=None, skip_marks=None, max_tokens=128):
    paths = invented_dataset(root, docs=4, folds=2, sents_per_sec=4)
    rseeds = replacement_seeds if replacement_seeds is not None else [103]
    mr = len(rseeds) if max_replacements is None else max_replacements
    cfg = invented_config(
        active=active if active is not None else ['role', 'flag_a', 'flag_b'],
        skip_marks=skip_marks if skip_marks is not None else ['rule_skip'],
        arms=arms if arms is not None else ['shared', 'only:role', 'only:flag_a'],
        seeds=seeds if seeds is not None else [101, 102],
        replacement_seeds=rseeds,
        epochs=3,
        max_replacements=mr,
    )
    cfg['input']['max_tokens'] = max_tokens
    _write_json(paths['config'], cfg)
    run_dir = root / 'run'
    mtm.plan(paths, run_dir)
    plan_obj = mtm.build_plan(paths)
    engine = FakeEngine(plan_obj, stall_seeds=stall_seeds, nonfinite_seeds=nonfinite_seeds)
    mtm.fit(run_dir, folds=[0], arms=cfg['arms'], engine=engine)
    return paths, run_dir, plan_obj


class ExportAndSignalTests(unittest.TestCase):
    """Pure-Python tests that run in both gate .venv and training venv with zero skips."""

    def test_export_pins_hashes_and_preserves_distinct_per_head_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # flag_a stalls on seed 101 so role & flag_b keep [101, 102] while flag_a keeps [102, 103]
            _, run_dir, _ = _make_fake_run(
                root,
                arms=['shared'],
                seeds=[101, 102],
                replacement_seeds=[103],
                stall_seeds={('shared', 0, 101, 'flag_a')},
                max_replacements=1,
            )
            bundle_dir = root / 'bundle'
            res = mts.export(run_dir, arm='shared', fold=0, out=bundle_dir)
            manifest = json.loads((bundle_dir / 'bundle.json').read_text(encoding='utf-8'))

            self.assertEqual(manifest['schema'], 'move-tagger-bundle/1')
            self.assertEqual(manifest['arm'], 'shared')
            self.assertEqual(manifest['fold'], 0)
            self.assertEqual(manifest['active_heads'], ['role', 'flag_a', 'flag_b'])
            self.assertEqual(manifest['arm_heads'], ['role', 'flag_a', 'flag_b'])
            self.assertEqual(manifest['skip_marks'], ['rule_skip'])
            self.assertEqual(manifest['head_models']['role'], [101, 102])
            self.assertEqual(manifest['head_models']['flag_b'], [101, 102])
            self.assertEqual(manifest['head_models']['flag_a'], [102, 103])
            self.assertEqual({m['seed'] for m in manifest['models']}, {101, 102, 103})
            self.assertEqual(res['bundle_sha256'], manifest['bundle_sha256'])
            self.assertIn('move_tagger_serve.py', manifest['code_sha256'])
            self.assertIn('move_tagger_multi.py', manifest['code_sha256'])

            # Canonical bundle_sha256 matches excluding bundle_sha256
            body = {k: v for k, v in manifest.items() if k != 'bundle_sha256'}
            self.assertEqual(mtm._sha256_obj(body), manifest['bundle_sha256'])

            # Copied model files exist and match weights_sha256
            for m in manifest['models']:
                mp = bundle_dir / m['file']
                self.assertTrue(mp.is_file())
                self.assertEqual(mtm._sha256_file(mp), m['weights_sha256'])

            # load_bundle succeeds on intact bundle
            loaded = mts.load_bundle(bundle_dir)
            self.assertEqual(loaded['bundle_sha256'], manifest['bundle_sha256'])

            # Tampering with bundle.json or weights is refused
            tampered = dict(manifest)
            tampered['arm'] = 'only:role'
            _write_json(bundle_dir / 'bundle.json', tampered)
            with self.assertRaises(SystemExit):
                mts.load_bundle(bundle_dir)
            _write_json(bundle_dir / 'bundle.json', manifest)

            first_model = bundle_dir / manifest['models'][0]['file']
            first_model.write_bytes(first_model.read_bytes() + b'x')
            with self.assertRaises(SystemExit):
                mts.load_bundle(bundle_dir)

    def test_export_refuses_short_stalled_nonfinite_and_corrupt_weights(self):
        # Short / stalled fold (< K usable seeds)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(
                root,
                arms=['shared'],
                seeds=[101, 102],
                replacement_seeds=[103],
                stall_seeds={('shared', 0, 101, 'role'), ('shared', 0, 102, 'role')},
                max_replacements=1,
            )
            with self.assertRaises(SystemExit):
                mts.export(run_dir, arm='shared', fold=0, out=root / 'bundle')

        # Non-finite model
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(
                root,
                arms=['shared'],
                seeds=[101, 102],
                replacement_seeds=[103],
                nonfinite_seeds={('shared', 0, 101)},
                max_replacements=1,
            )
            with self.assertRaises(SystemExit):
                mts.export(run_dir, arm='shared', fold=0, out=root / 'bundle')

        # Corrupt weights_sha256 on disk
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(root, arms=['shared'], seeds=[101, 102], replacement_seeds=[])
            stem = mtm._model_stem('shared', 101)
            wp = run_dir / 'fold-0' / f'{stem}.safetensors'
            wp.write_bytes(wp.read_bytes() + b'corrupt')
            with self.assertRaises(SystemExit):
                mts.export(run_dir, arm='shared', fold=0, out=root / 'bundle')

    def test_tracked_repo_output_guard(self):
        tracked_dir = mts.REPO / 'experiments' / '_should_not_create_mv60_bundle'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(root, arms=['shared'], seeds=[101], replacement_seeds=[])
            with self.assertRaises(SystemExit):
                mts.export(run_dir, arm='shared', fold=0, out=tracked_dir)
            self.assertFalse(tracked_dir.exists())

            bundle_dir = root / 'bundle'
            mts.export(run_dir, arm='shared', fold=0, out=bundle_dir)
            tracked_jsonl = mts.REPO / 'experiments' / '_should_not_create_mv60.jsonl'
            with self.assertRaises(SystemExit):
                mts.score(bundle_dir, root / 'sections.jsonl', tracked_jsonl)
            self.assertFalse(tracked_jsonl.exists())

    def test_score_mark_tie_rule_and_nonfinite_refusal_with_stub_engine(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(
                root, arms=['shared'], seeds=[101, 102], replacement_seeds=[],
            )
            bundle_dir = root / 'bundle'
            mts.export(run_dir, arm='shared', fold=0, out=bundle_dir)

            sec_path = root / 'in_sections.jsonl'
            _write_jsonl(sec_path, [{
                'doc': 'd0', 'section': 's0', 'heading': 'H',
                'paragraphs': [{'text': 'a b c', 'frame': ['one alpha', 'two beta', 'three other']}],
            }])

            class ExactProbEngine:
                precision = '32-bit'
                device = 'cpu'
                card = None

                def __init__(self, per_seed):
                    self._per_seed = per_seed

                def load(self, path):
                    # Extract seed from stem ...-s<seed>.safetensors
                    stem = Path(path).stem
                    seed = int(stem.rsplit('-s', 1)[1])
                    return seed

                def probabilities(self, seed, units):
                    return self._per_seed[seed]

            # Seed 101 & 102 average to exact 0.5 for sentence 0 (must be positive=False),
            # 0.500001 for sentence 1 (must be positive=True), 0.25 for sentence 2 (False).
            per_seed = {
                101: {
                    'role': [np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])],
                    'flag_a': [np.array([[0.6, 0.4], [0.499998, 0.500002], [0.8, 0.2]])],
                    'flag_b': [np.array([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]])],
                },
                102: {
                    'role': [np.array([[0.5, 0.4, 0.1], [0.3, 0.6, 0.1], [0.1, 0.2, 0.7]])],
                    'flag_a': [np.array([[0.4, 0.6], [0.5, 0.5], [0.7, 0.3]])],
                    'flag_b': [np.array([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]])],
                },
            }
            out_jsonl = root / 'preds.jsonl'
            mts.score(bundle_dir, sec_path, out_jsonl, engine=ExactProbEngine(per_seed))
            rows = _read_jsonl(out_jsonl)
            self.assertEqual(len(rows), 3)
            # Exact tie p == 0.5 -> positive is False (matching argmax over ('no', 'yes'))
            self.assertAlmostEqual(rows[0]['marks']['flag_a']['p'], 0.5, places=12)
            self.assertFalse(rows[0]['marks']['flag_a']['positive'])
            self.assertAlmostEqual(rows[0]['marks']['flag_b']['p'], 0.5, places=12)
            self.assertFalse(rows[0]['marks']['flag_b']['positive'])
            # Strictly > 0.5 -> positive is True
            self.assertGreater(rows[1]['marks']['flag_a']['p'], 0.5)
            self.assertTrue(rows[1]['marks']['flag_a']['positive'])
            self.assertEqual(rows[0]['role']['label'], 'alpha')
            self.assertAlmostEqual(rows[0]['role']['confidence'], 0.6, places=12)
            self.assertEqual(rows[0]['n_chunks'], 1)
            self.assertEqual(rows[0]['n_models'], 2)

            # Non-finite probabilities are refused
            bad_per_seed = {
                101: {
                    'role': [np.array([[np.nan, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])],
                    'flag_a': [np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])],
                    'flag_b': [np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])],
                },
                102: per_seed[102],
            }
            with self.assertRaises(SystemExit):
                mts.score(bundle_dir, sec_path, root / 'bad.jsonl', engine=ExactProbEngine(bad_per_seed))

    def test_to_signals_enforces_i4_and_i6_gates(self):
        preds = [
            {
                'doc': 'doc01', 'section': 's0', 'sentence': 0,
                'role': {'label': 'alpha', 'confidence': 0.82, 'probs': {'alpha': 0.82, 'beta': 0.10, 'other': 0.08}},
                'marks': {'flag_a': {'p': 0.7, 'positive': True}},
                'n_chunks': 1, 'n_models': 2,
            },
            {
                'doc': 'doc01', 'section': 's0', 'sentence': 1,
                'role': None,
                'marks': {'flag_a': {'p': 0.3, 'positive': False}},
                'n_chunks': 1, 'n_models': 2,
            },
        ]
        # Default flags (I6: move enabled=False) -> returns []
        self.assertEqual(
            mts.to_signals(preds, method_ref='mv60-test', computed_at='2026-12-15T00:00:00Z'),
            [],
        )
        self.assertEqual(
            mts.to_signals(preds, method_ref='mv60-test', computed_at='2026-12-15T00:00:00Z',
                           flags=default_flags()),
            [],
        )
        # Explicitly enabled move flag emits valid Signal and skips role=None
        enabled_flags = dict(default_flags())
        enabled_flags['move'] = SignalFlag('move', ('G-01', 'G-04'), enabled=True)
        sigs = mts.to_signals(
            preds, method_ref='mv60-test', layer='provisional',
            computed_at='2026-12-15T00:00:00Z', flags=enabled_flags,
        )
        self.assertEqual(len(sigs), 1)
        sig = sigs[0]
        self.assertIsInstance(sig, Signal)
        self.assertEqual(sig.node_id, 'doc01:s0:0')
        self.assertEqual(sig.level, 'sentence')
        self.assertEqual(sig.kind, 'move')
        self.assertEqual(sig.value, 'alpha')
        self.assertAlmostEqual(sig.confidence, 0.82, places=12)
        self.assertEqual(sig.method_ref, 'mv60-test')
        self.assertEqual(sig.layer, 'provisional')
        self.assertEqual(sig.computed_at, '2026-12-15T00:00:00Z')

        # Malformed flags refused
        with self.assertRaises((TypeError, ValueError)):
            mts.to_signals(preds, method_ref='mv60-test', computed_at='2026-12-15T00:00:00Z',
                           flags={'move': True})
        with self.assertRaises((TypeError, ValueError)):
            mts.to_signals(preds, method_ref='mv60-test', computed_at='2026-12-15T00:00:00Z',
                           flags={})

    def test_bench_config_validation_refuses_missing_unknown_and_excess_k(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(root, arms=['shared'], seeds=[101, 102], replacement_seeds=[])
            bundle_dir = root / 'bundle'
            mts.export(run_dir, arm='shared', fold=0, out=bundle_dir)

            base_cfg = {
                'warmup_rounds': 1,
                'timed_rounds': 2,
                'ensemble_sizes': [1, 2],
                'length_bins_tokens': [32, 64],
                'report_sections': 3,
                'report_sentences': 9,
                'reference_section_s': 0.3,
                'reference_report_s': 10.0,
                'precision': '32-bit',
                'seed': 60001,
            }
            # Missing key
            missing = dict(base_cfg)
            del missing['seed']
            p = root / 'missing.json'
            _write_json(p, missing)
            with self.assertRaises(SystemExit):
                mts.bench(bundle_dir, p, root / 'out_missing')

            # Unknown key
            extra = dict(base_cfg)
            extra['unexpected'] = 1
            p = root / 'extra.json'
            _write_json(p, extra)
            with self.assertRaises(SystemExit):
                mts.bench(bundle_dir, p, root / 'out_extra')

            # Ensemble size > K (bundle has K=2)
            too_big = dict(base_cfg)
            too_big['ensemble_sizes'] = [1, 3]
            p = root / 'too_big.json'
            _write_json(p, too_big)
            with self.assertRaises(SystemExit):
                mts.bench(bundle_dir, p, root / 'out_big')

            # Duplicate key in JSON
            dup_p = root / 'dup.json'
            dup_p.write_text('{"seed": 1, "seed": 2}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mts.bench(bundle_dir, dup_p, root / 'out_dup')

    def test_score_distinct_per_head_seeds_and_hf_digest_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, run_dir, _ = _make_fake_run(
                root,
                arms=['shared'],
                seeds=[101, 102],
                replacement_seeds=[103],
                stall_seeds={('shared', 0, 101, 'flag_a')},
                max_replacements=1,
            )
            bundle_dir = root / 'bundle'
            mts.export(run_dir, arm='shared', fold=0, out=bundle_dir)

            sec_path = root / 'in_sections.jsonl'
            _write_jsonl(sec_path, [{
                'doc': 'd0', 'section': 's0', 'heading': 'H',
                'paragraphs': [{'text': 'a b', 'frame': ['one alpha', 'two beta']}],
            }])

            class CountingEngine:
                precision = '32-bit'
                device = 'cpu'
                card = None

                def __init__(self):
                    self.loaded = []

                def load(self, path):
                    seed = int(Path(path).stem.rsplit('-s', 1)[1])
                    self.loaded.append(seed)
                    return seed

                def probabilities(self, seed, units):
                    # Seed 101 -> role=[0.8, 0.1, 0.1], flag_a=[0.9, 0.1], flag_b=[0.2, 0.8]
                    # Seed 102 -> role=[0.6, 0.2, 0.2], flag_a=[0.4, 0.6], flag_b=[0.4, 0.6]
                    # Seed 103 -> role=[0.1, 0.8, 0.1], flag_a=[0.2, 0.8], flag_b=[0.9, 0.1]
                    table = {
                        101: {'role': [[0.8, 0.1, 0.1]] * 2, 'flag_a': [[0.9, 0.1]] * 2, 'flag_b': [[0.2, 0.8]] * 2},
                        102: {'role': [[0.6, 0.2, 0.2]] * 2, 'flag_a': [[0.4, 0.6]] * 2, 'flag_b': [[0.4, 0.6]] * 2},
                        103: {'role': [[0.1, 0.8, 0.1]] * 2, 'flag_a': [[0.2, 0.8]] * 2, 'flag_b': [[0.9, 0.1]] * 2},
                    }
                    return {h: [np.array(v, dtype=np.float64)] for h, v in table[seed].items()}

            eng = CountingEngine()
            out_jsonl = root / 'out.jsonl'
            mts.score(bundle_dir, sec_path, out_jsonl, engine=eng)
            # Each unique checkpoint loaded exactly once
            self.assertEqual(sorted(eng.loaded), [101, 102, 103])
            rows = _read_jsonl(out_jsonl)
            # role uses [101, 102] -> mean alpha = 0.7 (not contaminated by 103)
            self.assertAlmostEqual(rows[0]['role']['probs']['alpha'], 0.7, places=12)
            # flag_a uses [102, 103] -> mean p_yes = (0.6 + 0.8) / 2 = 0.7 (not contaminated by 101)
            self.assertAlmostEqual(rows[0]['marks']['flag_a']['p'], 0.7, places=12)
            # flag_b uses [101, 102] -> mean p_yes = (0.8 + 0.6) / 2 = 0.7
            self.assertAlmostEqual(rows[0]['marks']['flag_b']['p'], 0.7, places=12)

            # Verify HF encoder digest check in load_bundle refuses tampered HF file
            hf_dir = root / 'fake_hf'
            hf_dir.mkdir()
            fsha = {}
            for name in ('config.json', 'model.safetensors', 'tokenizer.json'):
                fp = hf_dir / name
                fp.write_bytes(f'content-{name}'.encode('utf-8'))
                fsha[name] = mtm._sha256_file(fp)
            manifest = json.loads((bundle_dir / 'bundle.json').read_text(encoding='utf-8'))
            manifest['encoder'] = {
                'kind': 'hf', 'model_dir': str(hf_dir), 'files_sha256': fsha,
                'attention': 'sdpa', 'precision': 'bf16',
            }
            del manifest['bundle_sha256']
            manifest['bundle_sha256'] = mtm._sha256_obj(manifest)
            _write_json(bundle_dir / 'bundle.json', manifest)
            self.assertEqual(mts.load_bundle(bundle_dir)['bundle_sha256'], manifest['bundle_sha256'])
            # Tamper with model.safetensors -> refused
            (hf_dir / 'model.safetensors').write_bytes(b'tampered')
            with self.assertRaises(SystemExit):
                mts.load_bundle(bundle_dir)


@unittest.skipUnless(HAS_TORCH, 'PyTorch is installed in /work/embed-write-train/venv/bin/python')
class TorchServeTests(unittest.TestCase):
    """Real PyTorch TinyEncoder tests (run in training venv with 0 skips)."""

    def test_score_exact_ensemble_parity_only_arm_and_multichunk(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=4, folds=2, sents_per_sec=4)
            cfg = invented_config(
                active=['role', 'flag_a', 'flag_b'],
                skip_marks=['rule_skip'],
                arms=['shared', 'only:role', 'only:flag_a'],
                seeds=[501, 502],
                replacement_seeds=[],
                epochs=6,
                stall_threshold=0.99,
                max_replacements=0,
            )
            for h in cfg['stall']:
                cfg['stall'][h]['epoch_share'] = 1.0
            cfg['input']['max_tokens'] = 40
            _write_json(paths['config'], cfg)
            run_dir = root / 'run'
            mtm.plan(paths, run_dir)
            mtm.fit(run_dir, folds=[0], arms=['shared', 'only:role', 'only:flag_a'], device='cpu')

            # Export shared, only:role, only:flag_a
            b_shared = root / 'b_shared'
            b_role = root / 'b_role'
            b_mark = root / 'b_mark'
            mts.export(run_dir, arm='shared', fold=0, out=b_shared)
            mts.export(run_dir, arm='only:role', fold=0, out=b_role)
            mts.export(run_dir, arm='only:flag_a', fold=0, out=b_mark)

            # Construct a long multi-chunk section (> 40 tokens, each paragraph < 40 tokens)
            paras = [
                {'text': f'kettle warm glaze lid s{p}a. steam rises gently here s{p}b.',
                 'frame': [f'kettle warm glaze lid s{p}a', f'steam rises gently here s{p}b']}
                for p in range(6)
            ]
            long_sec = {'doc': 'longdoc', 'section': 's_long', 'heading': 'Long Heading', 'paragraphs': paras}
            sec_path = root / 'long_sec.jsonl'
            _write_jsonl(sec_path, [long_sec])

            # Score with shared bundle
            out_shared = root / 'out_shared.jsonl'
            mts.score(b_shared, sec_path, out_shared, device='cpu')
            rows = _read_jsonl(out_shared)
            self.assertEqual(len(rows), 12)
            self.assertEqual([r['sentence'] for r in rows], list(range(12)))
            self.assertTrue(all(r['n_chunks'] > 1 for r in rows))
            self.assertTrue(all(r['n_models'] == 2 for r in rows))

            # Exact parity against manual mean of MV-58 TorchEngine.probabilities
            plan_obj = mtm.build_plan(paths)
            eng = mtm.TorchEngine(plan_obj, device='cpu')
            units = mtm.tokenize_section(long_sec, cfg['encoder'], cfg['input'])
            self.assertGreater(len(units), 1)
            manual = {h: [] for h in ['role', 'flag_a', 'flag_b']}
            for seed in (501, 502):
                stem = mtm._model_stem('shared', seed)
                net = eng.load(run_dir / 'fold-0' / f'{stem}.safetensors')
                pmap = eng.probabilities(net, units)
                for h in manual:
                    manual[h].append(np.concatenate(pmap[h], axis=0))
            mean_role = np.mean(manual['role'], axis=0)
            mean_fa = np.mean(manual['flag_a'], axis=0)
            mean_fb = np.mean(manual['flag_b'], axis=0)
            for idx, r in enumerate(rows):
                for ci, cname in enumerate(plan_obj.roles):
                    self.assertAlmostEqual(r['role']['probs'][cname], float(mean_role[idx, ci]), places=10)
                self.assertAlmostEqual(r['marks']['flag_a']['p'], float(mean_fa[idx, 1]), places=10)
                self.assertAlmostEqual(r['marks']['flag_b']['p'], float(mean_fb[idx, 1]), places=10)

            # only:role restricts marks to {} (no untrained head leakage)
            out_role = root / 'out_role.jsonl'
            mts.score(b_role, sec_path, out_role, device='cpu')
            rows_role = _read_jsonl(out_role)
            self.assertEqual(len(rows_role), 12)
            self.assertTrue(all(r['role'] is not None and r['marks'] == {} for r in rows_role))

            # only:flag_a sets role=None and exposes only flag_a
            out_mark = root / 'out_mark.jsonl'
            mts.score(b_mark, sec_path, out_mark, device='cpu')
            rows_mark = _read_jsonl(out_mark)
            self.assertEqual(len(rows_mark), 12)
            self.assertTrue(all(r['role'] is None and set(r['marks']) == {'flag_a'} for r in rows_mark))

            # to_signals on only:flag_a yields [] even when move flag is enabled
            enabled_flags = dict(default_flags())
            enabled_flags['move'] = SignalFlag('move', ('G-01', 'G-04'), enabled=True)
            self.assertEqual(
                mts.to_signals(rows_mark, method_ref='mv60-mark', computed_at='2026-12-15T00:00:00Z',
                               flags=enabled_flags),
                [],
            )

    def test_end_to_end_mv57_mv58_mv60_integration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scheme = {
                'other': 'Anything outside the named roles.',
                'examples_line': True,
                'roles': [
                    {
                        'name': 'claim', 'definition': 'States a claim.', 'test': 'Is it a claim?',
                        'examples': [
                            {'text': 'Example claim one.', 'doc': 'ex0', 'section': 'ex_s0'},
                            {'text': 'Example claim two.', 'doc': 'ex1', 'section': 'ex_s0'},
                        ],
                    },
                    {
                        'name': 'evidence', 'definition': 'Gives evidence.', 'test': 'Is it evidence?',
                        'examples': [
                            {'text': 'Example evidence one.', 'doc': 'ex0', 'section': 'ex_s1'},
                            {'text': 'Example evidence two.', 'doc': 'ex1', 'section': 'ex_s1'},
                        ],
                    },
                ],
                'marks': [
                    {
                        'name': 'hedged', 'definition': 'Contains hedging.', 'test': 'Is it hedged?',
                        'no': 'Direct statement.', 'yes_line': True,
                        'examples': [
                            {'text': 'It may hold.', 'doc': 'ex0', 'section': 'ex_s2'},
                            {'text': 'It could hold.', 'doc': 'ex1', 'section': 'ex_s2'},
                        ],
                    },
                ],
            }
            sections = []
            for d in range(4):
                frame = [f'kettle warm alpha {d}_{i}' if i % 2 == 0 else f'timber cold beta {d}_{i}' for i in range(4)]
                sections.append({
                    'doc': f'd{d}', 'section': 's0', 'area': f'a{d % 2}', 'use': 'main',
                    'heading': f'H{d}', 'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
                })

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(length).decode('utf-8'))
                    prompt = body['messages'][-1]['content']
                    said = re.findall(r'SENTENCE: (.*)', prompt)
                    is_mark = 'Question:' in prompt
                    lines = []
                    for i, _ in enumerate(said, 1):
                        if is_mark:
                            ans = 'yes' if i % 2 == 1 else 'no'
                        else:
                            ans = 'claim' if i % 2 == 1 else 'evidence'
                        lines.append(f'{i}: {ans}')
                    resp = json.dumps({
                        'model': body.get('model', 'fake'),
                        'choices': [{'finish_reason': 'stop', 'message': {'content': '\n'.join(lines)}}],
                        'usage': {'prompt_tokens': 10, 'completion_tokens': 10},
                    }).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

            server = socketserver.TCPServer(('127.0.0.1', 0), Handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cl_cfg = {
                    'readers': [
                        {
                            'provider': 'loopback', 'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': 'reader-a', 'timeout': 10, 'max_tokens': 128,
                            'roles_a_request': 4, 'marks_a_request': 4, 'tokens_per_byte': 0.5,
                            'price': None, 'cap_usd': None,
                        },
                        {
                            'provider': 'loopback', 'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': 'reader-b', 'timeout': 10, 'max_tokens': 128,
                            'roles_a_request': 4, 'marks_a_request': 4, 'tokens_per_byte': 0.5,
                            'price': None, 'cap_usd': None,
                        },
                    ],
                    'gates': {
                        'kappa': {'least': 0.5},
                        'soft': {'most_without': 0.2},
                        'relabel': {'share': 0.25, 'least': 0.5, 'seed': 1},
                        'examples': {'least': 2, 'documents': 2, 'areas': 2, 'seed': 2},
                        'folds': {'number': 2, 'seed': 3},
                        'audit': {'number': 2, 'seed': 4},
                    },
                }
                scheme_p, cl_cfg_p, sec_p = root / 'scheme.json', root / 'cl_config.json', root / 'sections.jsonl'
                _write_json(scheme_p, scheme)
                _write_json(cl_cfg_p, cl_cfg)
                _write_jsonl(sec_p, sections)
                cl_out = root / 'mv57_out'
                cl.plan({'scheme': scheme_p, 'config': cl_cfg_p, 'sections': sec_p}, cl_out)
                cl.label(cl_out, 'A')
                cl.label(cl_out, 'B')
                cl.report(cl_out)
            finally:
                server.shutdown()
                server.server_close()

            # MV-58 plan + fit (real PyTorch TinyEncoder)
            mtm_cfg_p = root / 'mtm_config.json'
            mtm_cfg = invented_config(
                active=['role', 'hedged'], skip_marks=[], arms=['shared'],
                seeds=[601, 602], replacement_seeds=[], epochs=8,
                stall_threshold=0.99, max_replacements=0,
            )
            mtm_cfg['training']['sections_per_update'] = 1
            for h in mtm_cfg['stall']:
                mtm_cfg['stall'][h]['epoch_share'] = 1.0
            _write_json(mtm_cfg_p, mtm_cfg)
            mtm_files = {
                'table': cl_out / 'table.jsonl',
                'sections': sec_p,
                'report': cl_out / 'report.json',
                'config': mtm_cfg_p,
            }
            mtm_out = root / 'mv58_out'
            mtm.plan(mtm_files, mtm_out)
            mtm.fit(mtm_out, folds=[0], arms=['shared'], device='cpu')

            # MV-60 export + score + to_signals
            bundle_dir = root / 'mv60_bundle'
            mts.export(mtm_out, arm='shared', fold=0, out=bundle_dir)
            preds_path = root / 'mv60_preds.jsonl'
            mts.score(bundle_dir, sec_p, preds_path, device='cpu')
            preds = _read_jsonl(preds_path)
            self.assertEqual(len(preds), 16)
            self.assertEqual(mts.to_signals(preds, method_ref='mv60-e2e', computed_at='2026-12-15T00:00:00Z'), [])
            enabled_flags = dict(default_flags())
            enabled_flags['move'] = SignalFlag('move', ('G-01', 'G-04'), enabled=True)
            sigs = mts.to_signals(preds, method_ref='mv60-e2e', computed_at='2026-12-15T00:00:00Z',
                                  flags=enabled_flags)
            self.assertEqual(len(sigs), 16)
            self.assertEqual(sigs[0].node_id, 'd0:s0:0')

    def test_bench_schema_multichunk_and_determinism_on_tiny_encoder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=4, folds=2, sents_per_sec=4)
            cfg = invented_config(
                active=['role', 'flag_a', 'flag_b'],
                skip_marks=['rule_skip'],
                arms=['shared'],
                seeds=[701, 702],
                replacement_seeds=[],
                epochs=6,
                stall_threshold=0.99,
                max_replacements=0,
            )
            for h in cfg['stall']:
                cfg['stall'][h]['epoch_share'] = 1.0
            cfg['input']['max_tokens'] = 64
            _write_json(paths['config'], cfg)
            run_dir = root / 'run'
            mtm.plan(paths, run_dir)
            mtm.fit(run_dir, folds=[0], arms=['shared'], device='cpu')

            bundle_dir = root / 'bundle'
            mts.export(run_dir, arm='shared', fold=0, out=bundle_dir)

            bench_cfg = {
                'warmup_rounds': 1,
                'timed_rounds': 2,
                'ensemble_sizes': [1, 2],
                'length_bins_tokens': [24, 48, 120],
                'report_sections': 4,
                'report_sentences': 16,
                'reference_section_s': 0.3,
                'reference_report_s': 10.0,
                'precision': '32-bit',
                'seed': 60001,
            }
            bench_cfg_p = root / 'bench_config.json'
            _write_json(bench_cfg_p, bench_cfg)

            out1 = root / 'bench1'
            out2 = root / 'bench2'
            r1 = mts.bench(bundle_dir, bench_cfg_p, out1, device='cpu')
            r2 = mts.bench(bundle_dir, bench_cfg_p, out2, device='cpu')

            self.assertTrue((out1 / 'bench_results.json').is_file())
            self.assertEqual(r1['schema'], 'move-tagger-bench/1')
            self.assertEqual(r1['bundle_sha256'], r2['bundle_sha256'])
            self.assertEqual(r1['synthetic_sha256'], r2['synthetic_sha256'])
            self.assertEqual(set(r1['ensembles'].keys()), {'1', '2'})

            e2 = r1['ensembles']['2']
            self.assertEqual(len(e2['bins']), 3)
            # 120-token bin exceeds max_tokens=64 so must split into multiple chunks
            long_bin = e2['bins'][-1]
            self.assertEqual(long_bin['target_tokens'], 120)
            self.assertGreater(long_bin['n_chunks'], 1)
            self.assertEqual(e2['report']['sections'], 4)
            self.assertEqual(e2['report']['sentences'], 16)
            self.assertAlmostEqual(e2['S'], max(b['p95_s'] for b in e2['bins']), places=12)
            self.assertAlmostEqual(e2['W'], e2['report']['p95_s'], places=12)
            self.assertIn('peak_vram_mb', r1)


if __name__ == '__main__':
    unittest.main()
