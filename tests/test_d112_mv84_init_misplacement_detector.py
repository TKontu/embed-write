"""Tests for MV-99: D-112 Move-Initialized ModernBERT-large (MV-84 395M) Cross-Paragraph Misplacement Detector."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mv84_init_misplacement_detector as m99


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')


def _make_synthetic_upstream_files(root: Path) -> dict[str, Path]:
    """Create minimal dummy upstream files for raw-byte freeze/verify-freeze testing (31 files across 7 groups)."""
    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv94 = root / 'mv94'
    mv97 = root / 'mv97'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_large'

    for d in (mv84, mv91, mv94, mv97, units.parent, vecs, model):
        d.mkdir(parents=True, exist_ok=True)

    # Deliberately put invalid JSON/NPY/safetensors bytes in upstream files to prove freeze NEVER parses them!
    for rel in m99.MV84_FILES:
        p = mv84 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'RAW-MV84-{rel}-NOT-JSON'.encode('utf-8'))
    (mv91 / 'results.json').write_bytes(b'RAW-MV91-NOT-JSON')
    for name in m99.MV94_FILES:
        (mv94 / name).write_bytes(f'RAW-MV94-{name}-NOT-JSON'.encode('utf-8'))
    for name in m99.MV97_FILES:
        (mv97 / name).write_bytes(f'RAW-MV97-{name}-NOT-JSON'.encode('utf-8'))
    units.write_bytes(b'RAW-UNITS-NOT-JSONL')
    (vecs / 'vectors-sentence.npy').write_bytes(b'RAW-NPY-NOT-A-VALID-ARRAY')
    (vecs / 'vectors-sentence.json').write_bytes(b'RAW-VECS-META-NOT-JSON')
    for name in m99.MODERNBERT_LARGE_FILES:
        (model / name).write_bytes(f'RAW-MODERNBERT-LARGE-{name}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv94_dir': mv94,
        'mv97_dir': mv97,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
    }


def _make_eval_fixture(root: Path, *, n_docs: int = 10, n_folds: int = 5) -> dict:
    """Build a synthetic 5-fold multi-paragraph dataset with mv91/mv94/mv97 parity fixtures and OOF predictions."""
    rng = np.random.default_rng(12345)
    all_docs = [f'doc_{i:02d}' for i in range(n_docs)]
    fold_of_doc = {d: i % n_folds for i, d in enumerate(all_docs)}

    meta_items: list[dict] = []
    pa_journal: list[dict] = []
    bge_list: list[float] = []
    mv97_list: list[float] = []
    mv99_list: list[float] = []
    y_list: list[int] = []
    fold_list: list[int] = []
    doc_list: list[str] = []

    for d_i, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        for s_i in range(20):
            y_val = 1 if s_i < 2 else 0
            item_id = f'A_sec{d_i:04d}_{"pos" if y_val else "neg"}_{s_i:02d}'
            bge_val = float(rng.normal(1.1 if y_val else -0.2, 0.8))
            mv97_val = float(rng.normal(1.8 if y_val else -1.1, 0.8))
            mv99_val = float(rng.normal(2.8 if y_val else -1.6, 0.7))
            in_funnel = (bge_val > -0.1) or (y_val == 1 and s_i == 0)
            meta_items.append({
                'item_id': item_id,
                'doc': doc,
                'fold': fold,
                'y': y_val,
                'bge_centred_loo': bge_val,
                'true_home_paragraph': 1,
                'in_funnel': bool(in_funnel),
            })
            if in_funnel:
                pa_journal.append({
                    'item_id': item_id,
                    'part': 'A',
                    'status': 'ok',
                    'parsed': {
                        'misplaced': bool(y_val == 1 and bge_val > 0.5),
                        'score': 4 if y_val == 1 else (1 if bge_val > 0.3 else 0),
                        'better_paragraph': 1 if y_val == 1 else None,
                    },
                })
            bge_list.append(bge_val)
            mv97_list.append(mv97_val)
            mv99_list.append(mv99_val)
            y_list.append(y_val)
            fold_list.append(fold)
            doc_list.append(doc)

    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv94 = root / 'mv94'
    mv97 = root / 'mv97'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_large'
    out = root / 'out'
    rec = root / 'prereg.json'

    for d in (mv84, mv91, mv94, mv97, units.parent, vecs, model, out):
        d.mkdir(parents=True, exist_ok=True)
    for rel in m99.MV84_FILES:
        p = mv84 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'SYNTH-MV84-{rel}'.encode('utf-8'))
    units.write_bytes(b'SYNTH-UNITS')
    (vecs / 'vectors-sentence.npy').write_bytes(b'SYNTH-NPY')
    (vecs / 'vectors-sentence.json').write_bytes(b'SYNTH-VECS-META')
    for name in m99.MODERNBERT_LARGE_FILES:
        (model / name).write_bytes(f'SYNTH-MODEL-{name}'.encode('utf-8'))

    from experiments import d112_5x_g05_operational_discovery as g05
    from experiments import d112_5x_g05_operational_rescue as rescue

    bge_arr = np.asarray(bge_list, dtype=np.float64)
    mv97_arr = np.asarray(mv97_list, dtype=np.float64)
    mv99_arr = np.asarray(mv99_list, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.int8)
    folds_arr = np.asarray(fold_list, dtype=np.int64)
    pa_by_id = {r['item_id']: r['parsed'] for r in pa_journal}
    slow_raw = np.zeros(len(meta_items), dtype=np.float64)
    for idx, m in enumerate(meta_items):
        if m['in_funnel']:
            slow_raw[idx] = float(pa_by_id[m['item_id']]['score']) / 5.0
    slow_tiebroken = slow_raw + m99.SLOW_TIEBREAK_EPS * g05._sigmoid(bge_arr)

    mv97_hyb_oof, _ = m99._fit_oof_logistic(
        [bge_arr, mv97_arr], y_arr, folds_arr, n_folds=n_folds, arm_name='mv97_hybrid_trained_bge_oof',
    )

    ref_bge = rescue.evaluate_oof_operational_metrics_safe(
        bge_arr, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m99.BOOT_SEED,
    )
    ref_slow = rescue.evaluate_oof_operational_metrics_safe(
        slow_tiebroken, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m99.BOOT_SEED,
    )
    ref_mv97_base = rescue.evaluate_oof_operational_metrics_safe(
        mv97_arr, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m99.BOOT_SEED,
    )
    ref_mv97_hyb = rescue.evaluate_oof_operational_metrics_safe(
        mv97_hyb_oof, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m99.BOOT_SEED,
    )

    _write_json(mv91 / 'results.json', {
        'part_a_placement': {'task_a1_1to1': {'arms': {'bge_centred_loo': ref_bge}}},
    })
    _write_json(mv94 / 'funnel_manifest.json', {
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_a': {
            'n_total': len(meta_items),
            'n_pos': int(np.sum(y_arr == 1)),
            'n_neg': int(np.sum(y_arr == 0)),
            'all_items_meta': meta_items,
        },
    })
    _write_jsonl(mv94 / 'part_a_journal.jsonl', pa_journal)
    _write_json(mv94 / 'results.json', {
        'part_a_placement': {
            'arms': {
                'fast_bge_centred_loo': ref_bge,
                'slow_gemma_score': ref_slow,
            },
        },
    })
    np.savez(
        mv97 / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in meta_items]),
        logits=mv97_arr,
        probs=g05._sigmoid(mv97_arr),
        y=y_arr,
        folds=folds_arr,
        bge_centred_loo=bge_arr,
        doc_ids=np.asarray(doc_list),
    )
    _write_json(mv97 / 'results.json', {
        'arms': {
            'fast_bge_centred_loo': ref_bge,
            'slow_gemma_score': ref_slow,
            'trained_modernbert_base': ref_mv97_base,
            'hybrid_trained_bge_oof': ref_mv97_hyb,
        },
    })

    m99.freeze(
        mv84_dir=mv84,
        mv91_results_path=mv91 / 'results.json',
        mv94_dir=mv94,
        mv97_dir=mv97,
        units_path=units,
        vectors_dir=vecs,
        model_dir=model,
        out=out,
        record_path=rec,
        expected_sha256=None,
    )
    ver = m99.verify_freeze(
        out=out,
        mv84_dir=mv84,
        mv91_results_path=mv91 / 'results.json',
        mv94_dir=mv94,
        mv97_dir=mv97,
        units_path=units,
        vectors_dir=vecs,
        model_dir=model,
        record_path=rec,
        expected_sha256=None,
    )

    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in meta_items]),
        logits=mv99_arr,
        probs=g05._sigmoid(mv99_arr),
        y=y_arr,
        folds=folds_arr,
        bge_centred_loo=bge_arr,
        doc_ids=np.asarray(doc_list),
    )
    _write_json(out / 'fit_summary.json', {
        'row': m99.ROW,
        'gate': m99.GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_items': len(meta_items),
        'n_folds': n_folds,
        'n_train_truncated_sections': 0,
        'n_train_truncated_sentences': 0,
        'n_eval_truncated_sections': 0,
        'n_eval_truncated_sentences': 0,
    })
    _write_json(out / 'latency.json', {
        'row': m99.ROW,
        'gate': m99.GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'timing_scope': 'gpu_forward_pass_with_h2d_copy_after_pretokenization',
        'n_warmup': 10,
        'n_sections': 246,
        'batch_size': 1,
        'median_ms_per_section': 42.5,
        'p95_ms_per_section': 78.0,
        'mean_ms_per_section': 45.1,
        'share_sections_under_100ms': 0.99,
        'peak_vram_mb': 2850.0,
    })

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv94_dir': mv94,
        'mv97_dir': mv97,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
        'out': out,
        'record_path': rec,
        'freeze_sha256': ver['freeze_sha256'],
    }


class TestD112Mv84InitMisplacementDetector(unittest.TestCase):
    def test_step1_blindness_hashes_raw_bytes_only_and_forbids_np_load_or_json_parse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv99-out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = m99.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertFalse(frz['model_weights_loaded'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['upstream_contents_read'])
            self.assertFalse(frz['mv91_results_parsed'])
            self.assertFalse(frz['mv94_results_parsed'])
            self.assertFalse(frz['mv97_results_parsed'])
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(
                set(frz['upstream_sha256']),
                {'mv84', 'mv91', 'mv94', 'mv97', 'v3_units', 'v3_vectors', 'modernbert_large'},
            )
            self.assertEqual(len(frz['upstream_sha256']['mv84']), 17)
            self.assertEqual(len(frz['upstream_sha256']['mv91']), 1)
            self.assertEqual(len(frz['upstream_sha256']['mv94']), 3)
            self.assertEqual(len(frz['upstream_sha256']['mv97']), 2)
            self.assertEqual(len(frz['upstream_sha256']['v3_units']), 1)
            self.assertEqual(len(frz['upstream_sha256']['v3_vectors']), 2)
            self.assertEqual(len(frz['upstream_sha256']['modernbert_large']), 5)
            self.assertEqual(
                frz['latency_spec']['timing_scope'],
                'gpu_forward_pass_with_h2d_copy_after_pretokenization',
            )

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in verify-freeze')):
                ver = m99.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

    def test_verify_freeze_tamper_detection_allow_step2_outputs_and_missing_files_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv99-out'
            rec = root / 'prereg.json'

            m99.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            # Extra Step-2 file fails without --allow-step2-outputs, passes with it
            extra = out / 'fit_summary.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m99.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            ver_ok = m99.verify_freeze(
                out=out, **paths, record_path=rec, expected_sha256=None, allow_step2_outputs=True,
            )
            self.assertTrue(ver_ok['ok'])
            extra.unlink()

            # Tampering mv84 fold checkpoint must fail closed
            ckpt = paths['mv84_dir'] / 'fold-2' / 'shared-s84001.safetensors'
            orig_ckpt = ckpt.read_bytes()
            ckpt.write_bytes(orig_ckpt + b'TAMPER')
            with self.assertRaises(SystemExit):
                m99.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            ckpt.write_bytes(orig_ckpt)

            # Tampering mv97 oof_predictions.npz must fail closed
            mv97_npz = paths['mv97_dir'] / 'oof_predictions.npz'
            orig_npz = mv97_npz.read_bytes()
            mv97_npz.write_bytes(orig_npz + b'TAMPER')
            with self.assertRaises(SystemExit):
                m99.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            mv97_npz.write_bytes(orig_npz)

            # Tampering ModernBERT-large model file must fail closed
            model_bin = paths['model_dir'] / 'model.safetensors'
            orig_bin = model_bin.read_bytes()
            model_bin.write_bytes(orig_bin + b'TAMPER')
            with self.assertRaises(SystemExit):
                m99.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            model_bin.write_bytes(orig_bin)

            # Tampering preregistration record must fail closed
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['cloud_spend_usd'] = 1.0
            _write_json(rec, rec_obj)
            with self.assertRaises(SystemExit):
                m99.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # Missing model file during freeze must fail closed
            model_bin.unlink()
            with self.assertRaises(SystemExit):
                m99.freeze(**paths, out=root / 'mv99-out-2', record_path=None, expected_sha256=None)

    def test_zero_doc_leakage_and_mv84_fold_match_assertion(self) -> None:
        m99.assert_zero_doc_leakage(['d1', 'd2', 'd3'], ['d4', 'd5'])
        with self.assertRaises(SystemExit):
            m99.assert_zero_doc_leakage(['d1', 'd2'], ['d2', 'd3'])
        with self.assertRaises(SystemExit):
            m99.assert_zero_doc_leakage([], ['d1'])

        mv84_folds = {'d0': 0, 'd1': 0, 'd2': 1, 'd3': 1, 'd4': 2}
        meta = {
            'fold': 0,
            'arm': 'shared',
            'seed': m99.MV84_INIT_SEED,
            'plan_sha256': 'abc123',
            'weights_sha256': 'def456',
        }
        m99.assert_mv84_fold_match(
            fold=0,
            train_docs=['d2', 'd3', 'd4'],
            val_docs=['d0', 'd1'],
            mv84_fold_of_doc=mv84_folds,
            ckpt_meta=meta,
            expected_plan_sha256='abc123',
            expected_weights_sha256='def456',
        )
        # Wrong val_docs vs mv84 fold-0 held-out docs must fail closed
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d1', 'd3', 'd4'],
                val_docs=['d0', 'd2'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta,
            )
        # Wrong checkpoint fold metadata must fail closed
        bad_meta = dict(meta, fold=1)
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d2', 'd3', 'd4'],
                val_docs=['d0', 'd1'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=bad_meta,
            )
        # Wrong weights_sha256 must fail closed
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d2', 'd3', 'd4'],
                val_docs=['d0', 'd1'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta,
                expected_weights_sha256='wrong_hash',
            )

    def test_mv84_fold_match_allows_doc_with_zero_eligible_sections_and_fails_closed(self) -> None:
        # 24-doc corpus analogue: d5 (assigned to fold 2) has 0 eligible multi-paragraph sections
        mv84_folds = {'d0': 0, 'd1': 0, 'd2': 1, 'd3': 1, 'd4': 2, 'd5': 2}
        full_folds = dict(mv84_folds)
        meta_f0 = {
            'fold': 0,
            'arm': 'shared',
            'seed': m99.MV84_INIT_SEED,
            'plan_sha256': 'abc123',
            'weights_sha256': 'def456',
        }
        meta_f2 = dict(meta_f0, fold=2)

        # Fold 0: d5 absent from eligible train_docs (strict subset of mv84_train_docs); passes
        m99.assert_mv84_fold_match(
            fold=0,
            train_docs=['d2', 'd3', 'd4'],
            val_docs=['d0', 'd1'],
            mv84_fold_of_doc=mv84_folds,
            ckpt_meta=meta_f0,
            fold_of_doc=full_folds,
            expected_plan_sha256='abc123',
            expected_weights_sha256='def456',
        )
        # Fold 2: d5 absent from eligible val_docs (strict subset of mv84_val_docs); passes
        m99.assert_mv84_fold_match(
            fold=2,
            train_docs=['d0', 'd1', 'd2', 'd3'],
            val_docs=['d4'],
            mv84_fold_of_doc=mv84_folds,
            ckpt_meta=meta_f2,
            fold_of_doc=full_folds,
            expected_plan_sha256='abc123',
            expected_weights_sha256='def456',
        )

        # Full fold map mismatch must fail closed
        bad_full_folds = dict(full_folds, d5=1)
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d2', 'd3', 'd4'],
                val_docs=['d0', 'd1'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta_f0,
                fold_of_doc=bad_full_folds,
            )

        # Cross-fold leak (held-out doc in train_docs) must fail closed
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d1', 'd2', 'd3', 'd4'],
                val_docs=['d0'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta_f0,
                fold_of_doc=full_folds,
            )

        # Cross-fold leak (train doc in val_docs) must fail closed
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d2', 'd3'],
                val_docs=['d0', 'd1', 'd4'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta_f0,
                fold_of_doc=full_folds,
            )

        # Unknown doc in train_docs must fail closed
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d2', 'd3', 'd4', 'd_unknown'],
                val_docs=['d0', 'd1'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta_f0,
                fold_of_doc=full_folds,
            )

        # Unknown doc in val_docs must fail closed
        with self.assertRaises(SystemExit):
            m99.assert_mv84_fold_match(
                fold=0,
                train_docs=['d2', 'd3', 'd4'],
                val_docs=['d0', 'd1', 'd_unknown'],
                mv84_fold_of_doc=mv84_folds,
                ckpt_meta=meta_f0,
                fold_of_doc=full_folds,
            )

    def test_extract_mv84_encoder_state_dict_ignores_heads_only_and_fails_closed(self) -> None:
        expected_keys = {
            'embeddings.tok_embeddings.weight',
            'layers.0.attn.Wqkv.weight',
            'final_norm.weight',
        }
        good_state = {
            'encoder.embeddings.tok_embeddings.weight': np.zeros((4, 4)),
            'encoder.layers.0.attn.Wqkv.weight': np.ones((4, 4)),
            'encoder.final_norm.weight': np.ones((4,)),
            'heads.role.weight': np.zeros((10, 4)),
            'heads.role.bias': np.zeros((10,)),
            'heads.claim.weight': np.zeros((2, 4)),
            'heads.claim.bias': np.zeros((2,)),
        }
        enc_state, ignored = m99.extract_mv84_encoder_state_dict(good_state, expected_keys)
        self.assertEqual(set(enc_state.keys()), expected_keys)
        self.assertEqual(
            ignored,
            ['heads.claim.bias', 'heads.claim.weight', 'heads.role.bias', 'heads.role.weight'],
        )

        # Missing encoder key must fail closed
        missing_state = {k: v for k, v in good_state.items() if k != 'encoder.final_norm.weight'}
        with self.assertRaises(SystemExit):
            m99.extract_mv84_encoder_state_dict(missing_state, expected_keys)

        # Unexpected encoder key must fail closed
        extra_enc = dict(good_state, **{'encoder.extra_layer.weight': np.zeros((4, 4))})
        with self.assertRaises(SystemExit):
            m99.extract_mv84_encoder_state_dict(extra_enc, expected_keys)

        # Unknown non-encoder/non-head key must fail closed
        bad_prefix = dict(good_state, **{'mystery.weight': np.zeros((2, 2))})
        with self.assertRaises(SystemExit):
            m99.extract_mv84_encoder_state_dict(bad_prefix, expected_keys)

    def test_synthetic_4swap_generator_invariants_and_determinism(self) -> None:
        sections = [
            {
                'doc': 'doc_a',
                'section': 'sec_1',
                'fold': 0,
                'paragraphs': [['A0.', 'A1.', 'A2.'], ['B0.', 'B1.'], ['C0.', 'C1.']],
                'eligible_para_ids': [0, 1, 2],
            },
            {
                'doc': 'doc_b',
                'section': 'sec_2',
                'fold': 1,
                'paragraphs': [['X0.', 'X1.'], ['Y0.', 'Y1.', 'Y2.']],
                'eligible_para_ids': [0, 1],
            },
        ]
        ex1 = m99.generate_synthetic_training_examples(
            sections, held_out_fold=0, epoch=0, seed=99000, moves_per_section=4, include_unperturbed=True,
        )
        ex2 = m99.generate_synthetic_training_examples(
            sections, held_out_fold=0, epoch=0, seed=99000, moves_per_section=4, include_unperturbed=True,
        )
        self.assertEqual(ex1, ex2)
        self.assertTrue(all(ex['doc'] == 'doc_b' for ex in ex1))
        self.assertTrue(all(ex['fold'] != 0 for ex in ex1))
        # 1 training section * (4 perturbed + 1 unperturbed) = 5 examples
        self.assertEqual(len(ex1), 5)
        self.assertEqual(sum(1 for ex in ex1 if ex['is_perturbed']), 4)
        self.assertEqual(sum(1 for ex in ex1 if not ex['is_perturbed']), 1)

        orig_sents = sorted(s for p in sections[1]['paragraphs'] for s in p)
        for ex in ex1:
            flat_sents = [s for p in ex['paragraphs'] for s in p]
            self.assertEqual(sorted(flat_sents), orig_sents)
            self.assertEqual(len(ex['labels']), len(flat_sents))
            if ex['is_perturbed']:
                self.assertEqual(sum(ex['labels']), 1)
                self.assertNotEqual(ex['src_para'], ex['dst_para'])
            else:
                self.assertEqual(sum(ex['labels']), 0)

    def test_truncation_safe_span_pooling_and_cosine_warmup_schedule(self) -> None:
        paragraphs = [
            ['Alpha one.', '', 'Beta two.'],
            ['Gamma three.', 'Delta four.'],
        ]
        text, char_spans = m99.format_section_with_spans(paragraphs)
        cutoff = text.index('[P2]')
        offsets: list[tuple[int, int]] = [(0, 0)]
        pos = 0
        for tok in text[:cutoff].split(' '):
            if not tok:
                continue
            idx = text.index(tok, pos)
            offsets.append((idx, idx + len(tok)))
            pos = idx + len(tok)
        offsets.append((0, 0))

        tok_spans, valid_mask, n_trunc = m99.map_char_spans_to_token_spans(char_spans, offsets)
        self.assertEqual(len(tok_spans), 5)
        self.assertEqual(valid_mask, [True, False, True, False, False])
        self.assertEqual(n_trunc, 3)

        hidden = np.arange(len(offsets) * 4, dtype=np.float64).reshape(len(offsets), 4)
        pooled = m99.pool_sentence_spans_numpy(hidden, tok_spans)
        self.assertEqual(pooled.shape, (5, 4))
        for i, (t0, t1) in enumerate(tok_spans):
            np.testing.assert_allclose(pooled[i], hidden[t0:t1].mean(axis=0))

        # Cosine warmup schedule: ramps up to 1.0 at end of warmup, decays smoothly to 0.0
        self.assertAlmostEqual(m99._cosine_warmup_lr_scale(0, 100, 10), 0.1, places=6)
        self.assertAlmostEqual(m99._cosine_warmup_lr_scale(9, 100, 10), 1.0, places=6)
        self.assertAlmostEqual(m99._cosine_warmup_lr_scale(10, 100, 10), 1.0, places=6)
        self.assertAlmostEqual(m99._cosine_warmup_lr_scale(55, 100, 10), 0.5, places=6)
        self.assertAlmostEqual(m99._cosine_warmup_lr_scale(100, 100, 10), 0.0, places=6)

    def test_oof_2feature_and_3feature_logistic_evaluate_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_eval_fixture(Path(td), n_docs=10, n_folds=5)
            res = m99.evaluate(
                out=fx['out'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv94_dir=fx['mv94_dir'],
                mv97_dir=fx['mv97_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                model_dir=fx['model_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
                bootstrap_draws=50,
            )

            expected_arms = {
                'fast_bge_centred_loo',
                'slow_gemma_score',
                'mv97_trained_modernbert_base',
                'mv97_hybrid_trained_bge_oof',
                'mv84_init_modernbert_large',
                'hybrid_mv84_large_bge_oof',
                'hybrid_mv84_large_mv97_bge_oof',
            }
            self.assertEqual(set(res['arms']), expected_arms)
            self.assertTrue(res['parity_check']['ok'])
            self.assertEqual(res['parity_check']['checked_fields'], 56)
            self.assertLessEqual(res['parity_check']['max_abs_diff'], m99.PARITY_ATOL)

            for fold_k, info in res['hybrid_mv84_large_bge_oof_folds'].items():
                self.assertTrue(info['converged'])
                self.assertEqual(len(info['weights']), 2)
                self.assertLessEqual(info['grad_norm'], m99.LOGISTIC_GTOL)
            for fold_k, info in res['hybrid_mv84_large_mv97_bge_oof_folds'].items():
                self.assertTrue(info['converged'])
                self.assertEqual(len(info['weights']), 3)
                self.assertLessEqual(info['grad_norm'], m99.LOGISTIC_GTOL)

            self.assertIn('mv84_init_placement_g05_verdict', res['verdicts'])
            self.assertIn('mv84_init_standalone_vs_base_verdict', res['verdicts'])
            self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_per_section')

            # Missing or False mv84_fold_doc_match_verified in fit_summary.json must fail closed
            fit_sum_path = fx['out'] / 'fit_summary.json'
            orig_fit_sum = json.loads(fit_sum_path.read_text(encoding='utf-8'))
            for bad_val in (False, None):
                bad_fit_sum = dict(orig_fit_sum)
                if bad_val is None:
                    bad_fit_sum.pop('mv84_fold_doc_match_verified', None)
                else:
                    bad_fit_sum['mv84_fold_doc_match_verified'] = bad_val
                _write_json(fit_sum_path, bad_fit_sum)
                with self.assertRaises(SystemExit):
                    m99.evaluate(
                        out=fx['out'],
                        mv84_dir=fx['mv84_dir'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv94_dir=fx['mv94_dir'],
                        mv97_dir=fx['mv97_dir'],
                        units_path=fx['units_path'],
                        vectors_dir=fx['vectors_dir'],
                        model_dir=fx['model_dir'],
                        record_path=fx['record_path'],
                        expected_sha256=None,
                        bootstrap_draws=50,
                    )
            _write_json(fit_sum_path, orig_fit_sum)

            # Tampering mv97/results.json must fail parity check (after re-freezing)
            mv97_res_path = fx['mv97_dir'] / 'results.json'
            mv97_res = json.loads(mv97_res_path.read_text(encoding='utf-8'))
            mv97_res['arms']['hybrid_trained_bge_oof']['pr_auc']['figure'] += 0.05
            _write_json(mv97_res_path, mv97_res)
            with self.assertRaises(SystemExit):
                m99.evaluate(
                    out=fx['out'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv94_dir=fx['mv94_dir'],
                    mv97_dir=fx['mv97_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    model_dir=fx['model_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                    bootstrap_draws=50,
                )

    def test_exhaustive_verdicts_and_fail_closed_latency(self) -> None:
        def _arm(p50: float = 0.20, r50: float = 0.50, ff50: float = 5.0) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _base_arms() -> dict:
            return {
                'fast_bge_centred_loo': _arm(),
                'slow_gemma_score': _arm(),
                'mv97_trained_modernbert_base': _arm(),
                'mv97_hybrid_trained_bge_oof': _arm(),
                'mv84_init_modernbert_large': _arm(),
                'hybrid_mv84_large_bge_oof': _arm(),
                'hybrid_mv84_large_mv97_bge_oof': _arm(),
            }

        def _base_diffs() -> dict:
            keys = (
                'mv84_init_modernbert_large_minus_fast_bge_centred_loo',
                'mv84_init_modernbert_large_minus_mv97_trained_modernbert_base',
                'hybrid_mv84_large_bge_oof_minus_mv97_hybrid_trained_bge_oof',
                'hybrid_mv84_large_bge_oof_minus_slow_gemma_score',
                'hybrid_mv84_large_mv97_bge_oof_minus_mv97_hybrid_trained_bge_oof',
                'hybrid_mv84_large_mv97_bge_oof_minus_slow_gemma_score',
            )
            return {k: {'delta_pr_auc': {'ci_lo': -0.05}} for k in keys}

        lat_ok = {'median_ms_per_section': 45.0}
        lat_slow = {'median_ms_per_section': 125.0}

        # 1. Baseline: no_gain_over_mv97_hybrid, no_standalone_gain_over_mv97_base, under_100ms
        v = m99.evaluate_verdicts(_base_arms(), _base_diffs(), lat_ok)
        self.assertEqual(v['mv84_init_placement_g05_verdict'], 'no_gain_over_mv97_hybrid')
        self.assertEqual(v['mv84_init_standalone_vs_base_verdict'], 'no_standalone_gain_over_mv97_base')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 2. Hybrid beats mv97_hybrid only; standalone beats mv97_base only; slow latency
        d2 = _base_diffs()
        d2['hybrid_mv84_large_bge_oof_minus_mv97_hybrid_trained_bge_oof']['delta_pr_auc']['ci_lo'] = 0.02
        d2['mv84_init_modernbert_large_minus_mv97_trained_modernbert_base']['delta_pr_auc']['ci_lo'] = 0.03
        v2 = m99.evaluate_verdicts(_base_arms(), d2, lat_slow)
        self.assertEqual(v2['mv84_init_placement_g05_verdict'], 'beats_mv97_hybrid_only_below_g05_bar')
        self.assertEqual(v2['mv84_init_standalone_vs_base_verdict'], 'mv84_large_beats_mv97_base_only')
        self.assertEqual(v2['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 3. 3-feature hybrid beats BOTH mv97_hybrid and gemma; standalone beats BOTH mv97_base and bge
        d3 = _base_diffs()
        d3['hybrid_mv84_large_mv97_bge_oof_minus_mv97_hybrid_trained_bge_oof']['delta_pr_auc']['ci_lo'] = 0.04
        d3['hybrid_mv84_large_mv97_bge_oof_minus_slow_gemma_score']['delta_pr_auc']['ci_lo'] = 0.01
        d3['mv84_init_modernbert_large_minus_mv97_trained_modernbert_base']['delta_pr_auc']['ci_lo'] = 0.05
        d3['mv84_init_modernbert_large_minus_fast_bge_centred_loo']['delta_pr_auc']['ci_lo'] = 0.02
        v3 = m99.evaluate_verdicts(_base_arms(), d3, lat_ok)
        self.assertEqual(v3['mv84_init_placement_g05_verdict'], 'beats_mv97_hybrid_and_gemma_below_g05_bar')
        self.assertEqual(v3['mv84_init_standalone_vs_base_verdict'], 'mv84_large_beats_mv97_base_and_bge')

        # 4. Rescues placement to G-05 bar (takes precedence)
        a4 = _base_arms()
        a4['hybrid_mv84_large_bge_oof'] = _arm(p50=0.72, r50=0.52, ff50=0.8)
        v4 = m99.evaluate_verdicts(a4, _base_diffs(), lat_ok)
        self.assertEqual(v4['mv84_init_placement_g05_verdict'], 'rescues_placement_to_g05_bar')

        # 5. Strictly fail-closed latency check on invalid values
        for bad_lat in (
            {},
            {'median_ms_per_section': None},
            {'median_ms_per_section': math.nan},
            {'median_ms_per_section': math.inf},
            {'median_ms_per_section': -math.inf},
            {'median_ms_per_section': 0.0},
            {'median_ms_per_section': -10.0},
            {'median_ms_per_section': True},
            {'median_ms_per_section': '42.0'},
        ):
            with self.assertRaises(ValueError):
                m99.evaluate_verdicts(_base_arms(), _base_diffs(), bad_lat)


if __name__ == '__main__':
    unittest.main()
