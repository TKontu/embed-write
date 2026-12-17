"""Tests for MV-112 Step 1: D-112 G-07.2 Fine-Tuned MV-84-Init ModernBERT-Large Cross-Encoder Support Retrieval Rescue."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g07_evprior_rerank_rescue as mv110
from experiments import d112_g07_modernbert_xenc_rescue as mv112
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_g07_evprior_rerank_rescue import _build_synthetic_mv110_fixture
from tests.test_d112_g07_support_retrieval_and_cross_para import _write_jsonl


def _build_synthetic_mv112_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 2,
    paras_per_sec: int = 3,
    dim: int = 16,
    seed: int = 112901,
) -> dict:
    """Build synthetic upstream fixture (37 pinned files: mv84+mv90+mv92+mv94+mv104+mv110+modernbert_large)."""
    mv112_out = root / 'mv112-r313'
    record_path = root / 'mv112_prereg.json'
    model_dir = root / 'modernbert_large'
    model_dir.mkdir(parents=True, exist_ok=True)

    if opaque_bytes_for_blindness:
        fx110 = _build_synthetic_mv110_fixture(root, opaque_bytes_for_blindness=True)
        mv84_dir = fx110['mv84_dir']
        mv84_hashes = dict(fx110['expected_sha256']['mv84'])
        for f in range(5):
            fdir = mv84_dir / f'fold-{f}'
            fdir.mkdir(parents=True, exist_ok=True)
            for ext in ('safetensors', 'json'):
                rel = f'fold-{f}/shared-s{mv112.MV84_INIT_SEED}.{ext}'
                p = mv84_dir / rel
                p.write_bytes(f'\x00\xffNOT_JSON_OPAQUE_mv84_{rel}'.encode('utf-8'))
                mv84_hashes[rel] = _sha256_file(p)

        mv110_dir = fx110['mv110_out']
        mv110_dir.mkdir(parents=True, exist_ok=True)
        mv110_hashes: dict[str, str] = {}
        for name in mv112.MV110_PINNED_FILES:
            p = mv110_dir / name
            p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_mv110_' + name.encode('utf-8'))
            mv110_hashes[name] = _sha256_file(p)

        mb_hashes: dict[str, str] = {}
        for name in mv112.MODERNBERT_LARGE_PINNED_FILES:
            p = model_dir / name
            p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_mb_' + name.encode('utf-8'))
            mb_hashes[name] = _sha256_file(p)

        expected_sha256 = {
            **fx110['expected_sha256'],
            'mv84': mv84_hashes,
            'mv110': mv110_hashes,
            'modernbert_large': mb_hashes,
        }
        return {
            'mv84_dir': mv84_dir,
            'mv90_results_path': fx110['mv90_results_path'],
            'mv92_dir': fx110['mv92_dir'],
            'mv94_dir': fx110['mv94_dir'],
            'mv104_dir': fx110['mv104_dir'],
            'mv110_dir': mv110_dir,
            'model_dir': model_dir,
            'mv112_out': mv112_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build full synthetic MV-110 upstream (including MV-84..MV-104..MV-110 results)
    fx110 = _build_synthetic_mv110_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        dim=dim,
        seed=seed,
    )
    mv110.freeze(
        mv84_dir=fx110['mv84_dir'],
        mv90_results_path=fx110['mv90_results_path'],
        mv92_dir=fx110['mv92_dir'],
        mv94_dir=fx110['mv94_dir'],
        mv104_dir=fx110['mv104_dir'],
        out=fx110['mv110_out'],
        record_path=fx110['record_path'],
        expected_sha256=fx110['expected_sha256'],
    )
    man110 = mv110.build_candidates(
        out=fx110['mv110_out'],
        mv84_dir=fx110['mv84_dir'],
        mv90_results_path=fx110['mv90_results_path'],
        mv92_dir=fx110['mv92_dir'],
        mv94_dir=fx110['mv94_dir'],
        mv104_dir=fx110['mv104_dir'],
        record_path=fx110['record_path'],
        expected_sha256=fx110['expected_sha256'],
    )
    for arm in mv110.MODEL_ARMS:
        rows = []
        for q in man110['queries']:
            pos_set = set(q['pos_eval_idxs'])
            scores = {
                str(i): (9 if c['eval_idx'] in pos_set else 2)
                for i, c in enumerate(q['rerank_candidates'], start=1)
            }
            ranked = [i for i, c in enumerate(q['rerank_candidates'], start=1) if c['eval_idx'] in pos_set][:5]
            rows.append({
                'item_id': q['query_id'],
                'model_arm': arm,
                'status': 'ok',
                'parsed': {
                    'ranked_candidate_ids': ranked,
                    'support_scores': scores,
                    'reason_code': 'direct_support_found' if ranked else 'no_direct_support_in_candidates',
                },
            })
        _write_jsonl(fx110['mv110_out'] / f'rerank_{arm}.jsonl', rows)

    res110 = mv110.evaluate(
        out=fx110['mv110_out'],
        mv84_dir=fx110['mv84_dir'],
        mv90_results_path=fx110['mv90_results_path'],
        mv92_dir=fx110['mv92_dir'],
        mv94_dir=fx110['mv94_dir'],
        mv104_dir=fx110['mv104_dir'],
        record_path=fx110['record_path'],
        expected_sha256=fx110['expected_sha256'],
        bootstrap_draws=10,
    )

    # Add synthetic MV-84 fold checkpoint files + metadata
    mv84_dir = fx110['mv84_dir']
    plan_sha = _sha256_file(mv84_dir / 'plan.json')
    mv84_hashes = dict(fx110['expected_sha256']['mv84'])
    for f in range(5):
        fdir = mv84_dir / f'fold-{f}'
        fdir.mkdir(parents=True, exist_ok=True)
        w_rel = f'fold-{f}/shared-s{mv112.MV84_INIT_SEED}.safetensors'
        m_rel = f'fold-{f}/shared-s{mv112.MV84_INIT_SEED}.json'
        w_path = mv84_dir / w_rel
        w_path.write_bytes(f'SYNTH_MV84_CKPT_{f}'.encode('utf-8'))
        w_sha = _sha256_file(w_path)
        _write_json(mv84_dir / m_rel, {
            'fold': f,
            'arm': 'shared',
            'seed': mv112.MV84_INIT_SEED,
            'plan_sha256': plan_sha,
            'weights_sha256': w_sha,
        })
        mv84_hashes[w_rel] = w_sha
        mv84_hashes[m_rel] = _sha256_file(mv84_dir / m_rel)

    mb_hashes: dict[str, str] = {}
    for name in mv112.MODERNBERT_LARGE_PINNED_FILES:
        p = model_dir / name
        p.write_bytes(f'SYNTH_MB_{name}'.encode('utf-8'))
        mb_hashes[name] = _sha256_file(p)

    mv110_dir = fx110['mv110_out']
    mv110_hashes = {f: _sha256_file(mv110_dir / f) for f in mv112.MV110_PINNED_FILES}
    expected_sha256 = {
        **fx110['expected_sha256'],
        'mv84': mv84_hashes,
        'mv110': mv110_hashes,
        'modernbert_large': mb_hashes,
    }
    return {
        'mv84_dir': mv84_dir,
        'mv90_results_path': fx110['mv90_results_path'],
        'mv92_dir': fx110['mv92_dir'],
        'mv94_dir': fx110['mv94_dir'],
        'mv104_dir': fx110['mv104_dir'],
        'mv110_dir': mv110_dir,
        'model_dir': model_dir,
        'mv112_out': mv112_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'man110': man110,
        'res110': res110,
    }


def _make_verdict_slices(
    *,
    primary_r5_all: float = 0.70,
    primary_r5_lo: float = 0.62,
    delta_vs_mv110_lo: float = -0.01,
    fast_xenc_r5_all: float | None = None,
    slow_mv110_r5_all: float = 0.6863,
    fast_minus_slow_lo: float = -0.01,
    primary_r5_b2: float = 0.72,
) -> dict:
    fast_r5 = primary_r5_all if fast_xenc_r5_all is None else fast_xenc_r5_all
    all_arms = {
        'mv104_evprior_oof': {'recall_at_5': {'figure': 0.6140, 'ci_lo': 0.55}},
        'mv110_evprior_rerank_2m_qwen': {'recall_at_5': {'figure': 0.6800, 'ci_lo': 0.60}},
        'mv110_two_layer_evprior_qwen38_oof': {'recall_at_5': {'figure': slow_mv110_r5_all, 'ci_lo': 0.62}},
        'mv110_two_layer_evprior_2m_oof': {'recall_at_5': {'figure': 0.6850, 'ci_lo': 0.62}},
        'mv112_modernbert_xenc_oof': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
        'two_layer_evprior_xenc_oof': {'recall_at_5': {'figure': fast_r5, 'ci_lo': primary_r5_lo}},
        'two_layer_evprior_xenc_qwen38_oof': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
        'two_layer_evprior_xenc_qwen2m_oof': {'recall_at_5': {'figure': primary_r5_all, 'ci_lo': primary_r5_lo}},
    }
    all_deltas = {}
    for arm in mv112.PRIMARY_ARMS:
        lo_val = fast_minus_slow_lo if arm == 'two_layer_evprior_xenc_oof' else delta_vs_mv110_lo
        all_deltas[f'{arm}_minus_mv110_two_layer_evprior_qwen38_oof'] = {
            'recall_at_5': {'figure': 0.01, 'ci_lo': lo_val},
        }
    b2_arms = {
        arm: {'recall_at_5': {'figure': primary_r5_b2, 'ci_lo': primary_r5_b2 - 0.05}}
        for arm in mv112.ALL_ARMS
    }
    return {
        'all_eligible': {'arms': all_arms, 'deltas': all_deltas},
        'mv94_b2_74_slice': {'arms': b2_arms, 'deltas': {}},
    }


class TestMV112ModernBertXencRescue(unittest.TestCase):
    def test_step1_blindness_hashes_37_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv112_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv112.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    model_dir=fx['model_dir'],
                    out=fx['mv112_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = mv112.verify_freeze(
                    out=fx['mv112_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    model_dir=fx['model_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv112_out'].iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertIs(frz['model_weights_loaded'], False)
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)

            total_files = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_files, 37)
            self.assertEqual(
                set(frz['upstream_sha256'].keys()),
                {'mv84', 'mv90', 'mv92', 'mv94', 'mv104', 'mv110', 'modernbert_large'},
            )

            # Fail closed on extra file in Step 1 out dir
            extra = fx['mv112_out'] / 'stray.txt'
            extra.write_text('stray', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv112.verify_freeze(
                    out=fx['mv112_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    model_dir=fx['model_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            extra.unlink()

            # Fail closed on tampered upstream file
            (fx['mv110_dir'] / 'results.json').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mv112.verify_freeze(
                    out=fx['mv112_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    model_dir=fx['model_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_mv84_fold_match_encoder_keys_and_pos_weight(self) -> None:
        mv84_folds = {'d0': 0, 'd1': 1, 'd2': 2, 'd3': 3, 'd4': 4}
        ckpt_meta = {'fold': 0, 'arm': 'shared', 'seed': mv112.MV84_INIT_SEED, 'plan_sha256': 'abc', 'weights_sha256': 'def'}
        mv112.assert_mv84_fold_match(
            fold=0,
            train_docs=['d1', 'd2', 'd3', 'd4'],
            val_docs=['d0'],
            mv84_fold_of_doc=mv84_folds,
            ckpt_meta=ckpt_meta,
            expected_plan_sha256='abc',
            expected_weights_sha256='def',
        )
        # Overlapping train/val docs must refuse
        with self.assertRaises(SystemExit):
            mv112.assert_mv84_fold_match(
                fold=0,
                train_docs=['d0', 'd1'],
                val_docs=['d0'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=ckpt_meta,
            )
        # Wrong fold in checkpoint metadata must refuse
        with self.assertRaises(SystemExit):
            mv112.assert_mv84_fold_match(
                fold=0,
                train_docs=['d1', 'd2', 'd3', 'd4'],
                val_docs=['d0'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta={**ckpt_meta, 'fold': 1},
            )

        # Encoder key extraction: exact 170 keys, ignoring heads.*
        exp_keys = {f'layers.{i}.weight' for i in range(170)}
        state = {f'encoder.{k}': i for i, k in enumerate(sorted(exp_keys))}
        state['heads.role.weight'] = 999
        state['heads.marks.bias'] = 888
        enc_sd, ignored = mv112.extract_mv84_encoder_state_dict(state, exp_keys)
        self.assertEqual(len(enc_sd), 170)
        self.assertEqual(set(ignored), {'heads.role.weight', 'heads.marks.bias'})
        with self.assertRaises(SystemExit):
            mv112.extract_mv84_encoder_state_dict({k: v for k, v in state.items() if k != 'encoder.layers.0.weight'}, exp_keys)

        # pos_weight formula: min(n_neg / max(n_pos, 1), 20.0)
        self.assertAlmostEqual(mv112._compute_pos_weight(n_pos=10, n_neg=150), 15.0, places=12)
        self.assertAlmostEqual(mv112._compute_pos_weight(n_pos=1, n_neg=500), 20.0, places=12)
        self.assertAlmostEqual(mv112._compute_pos_weight(n_pos=0, n_neg=5), 5.0, places=12)

    def test_build_candidates_top40_and_mv104_mv110_parity_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv112_fixture(Path(td))
            mv112.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                model_dir=fx['model_dir'],
                out=fx['mv112_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man = mv112.build_candidates(
                out=fx['mv112_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                model_dir=fx['model_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            self.assertTrue((fx['mv112_out'] / 'candidates_manifest.json').is_file())
            self.assertTrue(man['mv104_parity']['ok'])
            self.assertLessEqual(man['mv104_parity']['max_abs_diff'], 1e-12)
            self.assertTrue(man['mv110_parity']['ok'])
            self.assertLessEqual(man['mv110_parity']['max_abs_diff'], 1e-12)
            self.assertTrue(man['mv110_top20_exact_match'])
            self.assertEqual(man['top_k_xenc'], 40)
            self.assertGreater(man['n_all_eligible'], 0)

            for q, q110 in zip(man['queries'], fx['man110']['queries']):
                expected_k = min(40, len(q['candidate_eval_idxs']))
                self.assertEqual(len(q['xenc_candidates']), expected_k)
                self.assertEqual(q['stage1_top_k_eval_idxs'][:len(q110['stage1_top_k_eval_idxs'])], q110['stage1_top_k_eval_idxs'])
                top20_set = set(q110['stage1_top_k_eval_idxs'])
                for c in q['xenc_candidates']:
                    self.assertEqual(c['in_mv110_top20'], c['eval_idx'] in top20_set)

    def test_evaluate_end_to_end_4_primary_arms_parity_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv112_fixture(Path(td))
            mv112.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                model_dir=fx['model_dir'],
                out=fx['mv112_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man = mv112.build_candidates(
                out=fx['mv112_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                model_dir=fx['model_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            frz_sha = man['freeze_sha256']

            # Write synthetic OOF cross-encoder scores & latency benchmark
            oof_scores_by_query = {}
            for q in man['queries']:
                pos_set = set(q['pos_eval_idxs'])
                c_entries = []
                for c in q['xenc_candidates']:
                    logit = 3.0 if c['eval_idx'] in pos_set else -2.0
                    prob = 1.0 / (1.0 + math.exp(-logit))
                    c_entries.append({
                        'eval_idx': int(c['eval_idx']),
                        'xenc_logit': float(logit),
                        'xenc_prob': float(prob),
                    })
                oof_scores_by_query[q['query_id']] = {
                    'fold': int(q['fold']),
                    'candidates': c_entries,
                }
            _write_json(fx['mv112_out'] / 'oof_xenc_scores.json', {
                'row': mv112.ROW,
                'gate': mv112.GATE,
                'freeze_sha256': frz_sha,
                'zero_doc_leakage': True,
                'queries': oof_scores_by_query,
            })
            _write_json(fx['mv112_out'] / 'latency_benchmark.json', {
                'row': mv112.ROW,
                'gate': mv112.GATE,
                'freeze_sha256': frz_sha,
                'n_warmup': 5,
                'n_bench': 50,
                'median_ms': 42.5,
                'p95_ms': 51.0,
                'mean_ms': 43.1,
                'pct_under_250ms': 100.0,
                'peak_vram_mb': 1850.0,
            })

            res1 = mv112.evaluate(
                out=fx['mv112_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                model_dir=fx['model_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            res2 = mv112.evaluate(
                out=fx['mv112_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                model_dir=fx['model_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertEqual(res1, res2)
            self.assertTrue(res1['mv104_parity']['ok'])
            self.assertLessEqual(res1['mv104_parity']['max_abs_diff'], 1e-12)
            self.assertTrue(res1['mv110_parity']['ok'])
            self.assertLessEqual(res1['mv110_parity']['max_abs_diff'], 1e-12)

            expected_metrics = {
                'recall_at_5',
                'hit_at_5',
                'recall_at_1',
                'recall_at_20',
                'recall_at_40',
                'mrr',
                'ndcg_at_5',
                'same_section_hit_share',
            }
            for sl_name in ('all_eligible', 'mv94_b2_74_slice'):
                sl = res1['slices'][sl_name]
                self.assertEqual(set(sl['arms'].keys()), set(mv112.ALL_ARMS))
                for arm in mv112.ALL_ARMS:
                    self.assertEqual(set(sl['arms'][arm].keys()), expected_metrics)
                self.assertIn('two_layer_evprior_xenc_oof_minus_mv110_two_layer_evprior_qwen38_oof', sl['deltas'])

            # Check exact feature counts for the 3 two-layer OOF logistic arms
            expected_n_feats = {
                'two_layer_evprior_xenc_oof': 2,
                'two_layer_evprior_xenc_qwen38_oof': 4,
                'two_layer_evprior_xenc_qwen2m_oof': 5,
            }
            for arm, nf in expected_n_feats.items():
                finfo = res1['two_layer_oof_fold_info'][arm]
                self.assertEqual(len(finfo), 5)
                for fold_k, info in finfo.items():
                    self.assertTrue(info['converged'], f'{arm} fold {fold_k} did not converge')
                    self.assertLessEqual(info['grad_norm'], 1e-12)
                    self.assertEqual(len(info['weights']), nf)

            self.assertEqual(res1['verdicts']['xenc_latency_viability_verdict'], 'under_250ms_per_query')

            # Fail closed on freeze_sha256 mismatch in oof_xenc_scores.json
            _write_json(fx['mv112_out'] / 'oof_xenc_scores.json', {
                'row': mv112.ROW,
                'gate': mv112.GATE,
                'freeze_sha256': '0' * 64,
                'zero_doc_leakage': True,
                'queries': oof_scores_by_query,
            })
            with self.assertRaises(SystemExit):
                mv112.evaluate(
                    out=fx['mv112_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    model_dir=fx['model_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=10,
                )

    def test_evaluate_verdicts_exhaustive_4_axes_and_fail_closed(self) -> None:
        # 1. Rescues G-07.2 bar + fast clears slow + b2 clears + under 250ms
        v1 = mv112.evaluate_verdicts(
            _make_verdict_slices(primary_r5_all=0.82, primary_r5_lo=0.76, primary_r5_b2=0.81),
            {'median_ms': 120.0},
        )
        self.assertEqual(v1, {
            'g07_2_xenc_rescue_bar_verdict': 'rescues_g07_2_bar',
            'g07_2_fast_xenc_vs_slow_llm_verdict': 'fast_xenc_clears_or_matches_slow_llm',
            'g07_2_b2_slice_xenc_verdict': 'b2_slice_clears_g07_2_bar',
            'xenc_latency_viability_verdict': 'under_250ms_per_query',
        })

        # 2. Beats MV-110 below bar + fast matches via ci_lo >= -0.02 + b2 below + over 250ms
        v2 = mv112.evaluate_verdicts(
            _make_verdict_slices(
                primary_r5_all=0.75,
                primary_r5_lo=0.70,
                delta_vs_mv110_lo=0.01,
                fast_xenc_r5_all=0.68,
                slow_mv110_r5_all=0.6863,
                fast_minus_slow_lo=-0.015,
                primary_r5_b2=0.79,
            ),
            {'median_ms': 250.1},
        )
        self.assertEqual(v2, {
            'g07_2_xenc_rescue_bar_verdict': 'beats_mv110_below_g07_2_bar',
            'g07_2_fast_xenc_vs_slow_llm_verdict': 'fast_xenc_clears_or_matches_slow_llm',
            'g07_2_b2_slice_xenc_verdict': 'b2_slice_below_g07_2_bar',
            'xenc_latency_viability_verdict': 'over_250ms_per_query',
        })

        # 3. No gain over MV-110 + slow LLM beats fast significantly + exact 250.0ms boundary
        v3 = mv112.evaluate_verdicts(
            _make_verdict_slices(
                primary_r5_all=0.64,
                primary_r5_lo=0.58,
                delta_vs_mv110_lo=-0.05,
                fast_xenc_r5_all=0.64,
                slow_mv110_r5_all=0.6863,
                fast_minus_slow_lo=-0.03,
                primary_r5_b2=0.65,
            ),
            {'median_ms': 250.0},
        )
        self.assertEqual(v3, {
            'g07_2_xenc_rescue_bar_verdict': 'no_gain_over_mv110',
            'g07_2_fast_xenc_vs_slow_llm_verdict': 'slow_llm_beats_fast_xenc_significantly',
            'g07_2_b2_slice_xenc_verdict': 'b2_slice_below_g07_2_bar',
            'xenc_latency_viability_verdict': 'under_250ms_per_query',
        })

        # 4. Fail-closed on None, NaN, inf, -inf, bool, empty dicts
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False, '0.99'):
            bad_slices = {
                'all_eligible': {
                    'arms': {
                        arm: {'recall_at_5': {'figure': bad, 'ci_lo': bad}}
                        for arm in mv112.ALL_ARMS
                    },
                    'deltas': {
                        f'{arm}_minus_mv110_two_layer_evprior_qwen38_oof': {
                            'recall_at_5': {'figure': bad, 'ci_lo': bad},
                        }
                        for arm in mv112.PRIMARY_ARMS
                    },
                },
                'mv94_b2_74_slice': {
                    'arms': {
                        arm: {'recall_at_5': {'figure': bad, 'ci_lo': bad}}
                        for arm in mv112.ALL_ARMS
                    },
                },
            }
            vf = mv112.evaluate_verdicts(bad_slices, {'median_ms': bad})
            self.assertEqual(vf, {
                'g07_2_xenc_rescue_bar_verdict': 'no_gain_over_mv110',
                'g07_2_fast_xenc_vs_slow_llm_verdict': 'slow_llm_beats_fast_xenc_significantly',
                'g07_2_b2_slice_xenc_verdict': 'b2_slice_below_g07_2_bar',
                'xenc_latency_viability_verdict': 'over_250ms_per_query',
            })

    def test_cli_subcommands_freeze_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv112_fixture(Path(td), opaque_bytes_for_blindness=True)
            common = [
                '--out', str(fx['mv112_out']),
                '--mv84-dir', str(fx['mv84_dir']),
                '--mv90-results', str(fx['mv90_results_path']),
                '--mv92-dir', str(fx['mv92_dir']),
                '--mv94-dir', str(fx['mv94_dir']),
                '--mv104-dir', str(fx['mv104_dir']),
                '--mv110-dir', str(fx['mv110_dir']),
                '--model-dir', str(fx['model_dir']),
                '--record', str(fx['record_path']),
            ]
            with mock.patch.object(mv112, 'DEFAULT_EXPECTED_SHA256', fx['expected_sha256']):
                rc1 = mv112.main(['freeze', *common])
                rc2 = mv112.main(['verify-freeze', *common])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertEqual(sorted(p.name for p in fx['mv112_out'].iterdir()), ['freeze.json'])


if __name__ == '__main__':
    unittest.main()
