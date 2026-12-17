"""Tests for MV-102: D-112 Long-Context Zero-Truncation & Multi-Seed MV-84-Initialized Misplacement Detector."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mv99_long_context_multiseed_misplacement as m102
from experiments import d112_trained_misplacement_detector as m97


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')


class _FakeWhitespaceTokenizer:
    """Deterministic offline tokenizer returning exact character offset_mapping without loading any HF weights."""

    def __call__(
        self,
        text: str,
        *,
        truncation: bool = False,
        max_length: int | None = None,
        return_offsets_mapping: bool = True,
        add_special_tokens: bool = True,
    ) -> dict:
        tokens = [(m.start(), m.end()) for m in re.finditer(r'\S+', text)]
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(101)
            offsets.append((0, 0))
        for idx, span in enumerate(tokens, start=1000):
            ids.append(idx)
            offsets.append(span)
        if add_special_tokens:
            ids.append(102)
            offsets.append((0, 0))
        if truncation and max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        out = {
            'input_ids': ids,
            'attention_mask': [1] * len(ids),
        }
        if return_offsets_mapping:
            out['offset_mapping'] = offsets
        return out


def _make_synthetic_upstream_files(root: Path) -> dict[str, Path]:
    """Create minimal dummy upstream files for raw-byte freeze/verify-freeze testing (53 files across 8 groups)."""
    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv94 = root / 'mv94'
    mv97 = root / 'mv97'
    mv99 = root / 'mv99'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_large'

    for d in (mv84, mv91, mv94, mv97, mv99, units.parent, vecs, model):
        d.mkdir(parents=True, exist_ok=True)

    # Deliberately write invalid JSON/NPY/safetensors bytes to prove freeze/verify-freeze NEVER parse them
    for rel in m102.MV84_FILES:
        p = mv84 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'RAW-MV84-{rel}-NOT-JSON'.encode('utf-8'))
    (mv91 / 'results.json').write_bytes(b'RAW-MV91-NOT-JSON')
    for name in m102.MV94_FILES:
        (mv94 / name).write_bytes(f'RAW-MV94-{name}-NOT-JSON'.encode('utf-8'))
    for name in m102.MV97_FILES:
        (mv97 / name).write_bytes(f'RAW-MV97-{name}-NOT-JSON'.encode('utf-8'))
    for name in m102.MV99_FILES:
        (mv99 / name).write_bytes(f'RAW-MV99-{name}-NOT-JSON'.encode('utf-8'))
    units.write_bytes(b'RAW-UNITS-NOT-JSONL')
    (vecs / 'vectors-sentence.npy').write_bytes(b'RAW-NPY-NOT-A-VALID-ARRAY')
    (vecs / 'vectors-sentence.json').write_bytes(b'RAW-VECS-META-NOT-JSON')
    for name in m102.MODERNBERT_LARGE_FILES:
        (model / name).write_bytes(f'RAW-MODERNBERT-LARGE-{name}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv94_dir': mv94,
        'mv97_dir': mv97,
        'mv99_dir': mv99,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
    }


def _make_eval_fixture(root: Path, *, n_docs: int = 10, n_folds: int = 5) -> dict:
    """Build a synthetic 5-fold dataset with mv91/mv94/mv97/mv99 parity fixtures and 3-seed MV-102 OOF predictions."""
    rng = np.random.default_rng(10242)
    all_docs = [f'doc_{i:02d}' for i in range(n_docs)]
    fold_of_doc = {d: i % n_folds for i, d in enumerate(all_docs)}

    meta_items: list[dict] = []
    pa_journal: list[dict] = []
    bge_list: list[float] = []
    mv97_list: list[float] = []
    mv99_list: list[float] = []
    s1_list: list[float] = []
    s2_list: list[float] = []
    s3_list: list[float] = []
    n_win_list: list[int] = []
    ex2048_list: list[bool] = []
    y_list: list[int] = []
    fold_list: list[int] = []
    doc_list: list[str] = []

    for d_i, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        for s_i in range(20):
            y_val = 1 if s_i < 2 else 0
            exceeded_2048 = bool(s_i % 4 == 0)
            item_id = f'A_sec{d_i:04d}_{"pos" if y_val else "neg"}_{s_i:02d}'
            bge_val = float(rng.normal(1.1 if y_val else -0.2, 0.8))
            mv97_val = float(rng.normal(1.8 if y_val else -1.1, 0.8))
            # Simulate MV-99 degradation on >2048 items and MV-102 recovery on >2048 items
            mv99_mu = (0.3 if exceeded_2048 else 2.5) if y_val else -1.4
            mv99_val = float(rng.normal(mv99_mu, 0.7))
            s1_val = float(rng.normal(2.9 if y_val else -1.7, 0.6))
            s2_val = float(rng.normal(3.0 if y_val else -1.8, 0.6))
            s3_val = float(rng.normal(3.1 if y_val else -1.8, 0.6))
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
            s1_list.append(s1_val)
            s2_list.append(s2_val)
            s3_list.append(s3_val)
            n_win_list.append(2 if exceeded_2048 else 1)
            ex2048_list.append(exceeded_2048)
            y_list.append(y_val)
            fold_list.append(fold)
            doc_list.append(doc)

    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv94 = root / 'mv94'
    mv97 = root / 'mv97'
    mv99 = root / 'mv99'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_large'
    out = root / 'out'
    rec = root / 'prereg.json'

    for d in (mv84, mv91, mv94, mv97, mv99, units.parent, vecs, model, out):
        d.mkdir(parents=True, exist_ok=True)
    for rel in m102.MV84_FILES:
        p = mv84 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'SYNTH-MV84-{rel}'.encode('utf-8'))
    units.write_bytes(b'SYNTH-UNITS')
    (vecs / 'vectors-sentence.npy').write_bytes(b'SYNTH-NPY')
    (vecs / 'vectors-sentence.json').write_bytes(b'SYNTH-VECS-META')
    for name in m102.MODERNBERT_LARGE_FILES:
        (model / name).write_bytes(f'SYNTH-MODEL-{name}'.encode('utf-8'))

    from experiments import d112_5x_g05_operational_discovery as g05
    from experiments import d112_5x_g05_operational_rescue as rescue

    bge_arr = np.asarray(bge_list, dtype=np.float64)
    mv97_arr = np.asarray(mv97_list, dtype=np.float64)
    mv99_arr = np.asarray(mv99_list, dtype=np.float64)
    seed_logits = np.vstack([
        np.asarray(s1_list, dtype=np.float64),
        np.asarray(s2_list, dtype=np.float64),
        np.asarray(s3_list, dtype=np.float64),
    ])
    ens_logits = seed_logits.mean(axis=0)
    y_arr = np.asarray(y_list, dtype=np.int8)
    folds_arr = np.asarray(fold_list, dtype=np.int64)
    pa_by_id = {r['item_id']: r['parsed'] for r in pa_journal}
    slow_raw = np.zeros(len(meta_items), dtype=np.float64)
    for idx, m in enumerate(meta_items):
        if m['in_funnel']:
            slow_raw[idx] = float(pa_by_id[m['item_id']]['score']) / 5.0
    slow_tiebroken = slow_raw + m102.SLOW_TIEBREAK_EPS * g05._sigmoid(bge_arr)

    mv97_hyb_oof, _ = m102._fit_oof_logistic(
        [bge_arr, mv97_arr], y_arr, folds_arr, n_folds=n_folds, arm_name='mv97_hybrid_trained_bge_oof',
    )
    mv99_hyb2_oof, _ = m102._fit_oof_logistic(
        [bge_arr, mv99_arr], y_arr, folds_arr, n_folds=n_folds, arm_name='mv99_hybrid_mv84_large_bge_oof',
    )
    mv99_hyb3_oof, _ = m102._fit_oof_logistic(
        [bge_arr, mv97_arr, mv99_arr], y_arr, folds_arr, n_folds=n_folds, arm_name='mv99_hybrid_mv84_large_mv97_bge_oof',
    )

    def _eval_ref(sc: np.ndarray) -> dict:
        return rescue.evaluate_oof_operational_metrics_safe(
            sc, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m102.BOOT_SEED,
        )

    ref_bge = _eval_ref(bge_arr)
    ref_slow = _eval_ref(slow_tiebroken)
    ref_mv97_base = _eval_ref(mv97_arr)
    ref_mv97_hyb = _eval_ref(mv97_hyb_oof)
    ref_mv99_base = _eval_ref(mv99_arr)
    ref_mv99_hyb2 = _eval_ref(mv99_hyb2_oof)
    ref_mv99_hyb3 = _eval_ref(mv99_hyb3_oof)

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
    np.savez(
        mv99 / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in meta_items]),
        logits=mv99_arr,
        probs=g05._sigmoid(mv99_arr),
        y=y_arr,
        folds=folds_arr,
        bge_centred_loo=bge_arr,
        doc_ids=np.asarray(doc_list),
    )
    _write_json(mv99 / 'results.json', {
        'arms': {
            'fast_bge_centred_loo': ref_bge,
            'slow_gemma_score': ref_slow,
            'mv97_trained_modernbert_base': ref_mv97_base,
            'mv97_hybrid_trained_bge_oof': ref_mv97_hyb,
            'mv84_init_modernbert_large': ref_mv99_base,
            'hybrid_mv84_large_bge_oof': ref_mv99_hyb2,
            'hybrid_mv84_large_mv97_bge_oof': ref_mv99_hyb3,
        },
    })

    m102.freeze(
        mv84_dir=mv84,
        mv91_results_path=mv91 / 'results.json',
        mv94_dir=mv94,
        mv97_dir=mv97,
        mv99_dir=mv99,
        units_path=units,
        vectors_dir=vecs,
        model_dir=model,
        out=out,
        record_path=rec,
        expected_sha256=None,
    )
    ver = m102.verify_freeze(
        out=out,
        mv84_dir=mv84,
        mv91_results_path=mv91 / 'results.json',
        mv94_dir=mv94,
        mv97_dir=mv97,
        mv99_dir=mv99,
        units_path=units,
        vectors_dir=vecs,
        model_dir=model,
        record_path=rec,
        expected_sha256=None,
    )

    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in meta_items]),
        seed_ids=np.asarray(m102.MV84_INIT_SEEDS, dtype=np.int64),
        seed_logits=seed_logits,
        seed_probs=g05._sigmoid(seed_logits),
        logits=ens_logits,
        probs=g05._sigmoid(ens_logits),
        y=y_arr,
        folds=folds_arr,
        bge_centred_loo=bge_arr,
        doc_ids=np.asarray(doc_list),
        eval_section_n_windows=np.asarray(n_win_list, dtype=np.int32),
        eval_section_exceeded_2048=np.asarray(ex2048_list, dtype=bool),
    )
    _write_json(out / 'fit_summary.json', {
        'row': m102.ROW,
        'gate': m102.GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_items': len(meta_items),
        'n_folds': n_folds,
        'n_seeds': m102.N_SEEDS,
        'n_eval_truncated_sentences': 0,
        'n_eval_windowed_sections': int(sum(1 for x in n_win_list if x > 1)),
        'n_eval_items_exceeded_2048': int(sum(ex2048_list)),
    })
    _write_json(out / 'latency.json', {
        'row': m102.ROW,
        'gate': m102.GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'timing_scope': m102.TIMING_SCOPE,
        'n_warmup': 10,
        'n_sections': 246,
        'batch_size': 1,
        'k1_median_ms_per_section': 48.2,
        'k1_p95_ms_per_section': 92.1,
        'k1_mean_ms_per_section': 51.4,
        'k1_share_sections_under_100ms': 0.96,
        'k3_median_ms_per_section': 142.5,
        'k3_p95_ms_per_section': 270.0,
        'k3_mean_ms_per_section': 152.0,
        'k3_share_sections_under_100ms': 0.22,
        'peak_vram_mb': 3120.0,
    })

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv94_dir': mv94,
        'mv97_dir': mv97,
        'mv99_dir': mv99,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
        'out': out,
        'record_path': rec,
        'freeze_sha256': ver['freeze_sha256'],
    }


class TestD112Mv99LongContextMultiseedMisplacement(unittest.TestCase):
    def test_step1_blindness_hashes_raw_bytes_only_and_forbids_np_load_or_json_parse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv102-out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = m102.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertFalse(frz['model_weights_loaded'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['upstream_contents_read'])
            self.assertFalse(frz['mv91_results_parsed'])
            self.assertFalse(frz['mv94_results_parsed'])
            self.assertFalse(frz['mv97_results_parsed'])
            self.assertFalse(frz['mv99_results_parsed'])
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(frz['model_spec']['max_length'], 4096)
            self.assertEqual(frz['model_spec']['mv84_init_seeds'], [84001, 84002, 84003])
            self.assertEqual(
                set(frz['upstream_sha256']),
                {'mv84', 'mv91', 'mv94', 'mv97', 'mv99', 'v3_units', 'v3_vectors', 'modernbert_large'},
            )
            self.assertEqual(len(frz['upstream_sha256']['mv84']), 37)
            self.assertEqual(len(frz['upstream_sha256']['mv91']), 1)
            self.assertEqual(len(frz['upstream_sha256']['mv94']), 3)
            self.assertEqual(len(frz['upstream_sha256']['mv97']), 2)
            self.assertEqual(len(frz['upstream_sha256']['mv99']), 2)
            self.assertEqual(len(frz['upstream_sha256']['v3_units']), 1)
            self.assertEqual(len(frz['upstream_sha256']['v3_vectors']), 2)
            self.assertEqual(len(frz['upstream_sha256']['modernbert_large']), 5)

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in verify-freeze')):
                ver = m102.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

    def test_verify_freeze_tamper_detection_allow_step2_outputs_and_missing_files_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv102-out'
            rec = root / 'prereg.json'

            m102.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            # Extra Step-2 file fails without allow_step2_outputs, passes with it
            extra = out / 'fit_summary.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m102.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            ver_ok = m102.verify_freeze(
                out=out, **paths, record_path=rec, expected_sha256=None, allow_step2_outputs=True,
            )
            self.assertTrue(ver_ok['ok'])
            extra.unlink()

            # Tampering mv84 seed s84003 checkpoint must fail closed
            ckpt = paths['mv84_dir'] / 'fold-3' / 'shared-s84003.safetensors'
            orig_ckpt = ckpt.read_bytes()
            ckpt.write_bytes(orig_ckpt + b'TAMPER')
            with self.assertRaises(SystemExit):
                m102.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            ckpt.write_bytes(orig_ckpt)

            # Tampering mv99 oof_predictions.npz must fail closed
            mv99_npz = paths['mv99_dir'] / 'oof_predictions.npz'
            orig_npz = mv99_npz.read_bytes()
            mv99_npz.write_bytes(orig_npz + b'TAMPER')
            with self.assertRaises(SystemExit):
                m102.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            mv99_npz.write_bytes(orig_npz)

            # Tampering ModernBERT-large model file must fail closed
            model_bin = paths['model_dir'] / 'model.safetensors'
            orig_bin = model_bin.read_bytes()
            model_bin.write_bytes(orig_bin + b'TAMPER')
            with self.assertRaises(SystemExit):
                m102.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            model_bin.write_bytes(orig_bin)

            # Tampering preregistration record must fail closed
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['cloud_spend_usd'] = 1.0
            _write_json(rec, rec_obj)
            with self.assertRaises(SystemExit):
                m102.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # Missing file during freeze must fail closed
            model_bin.unlink()
            with self.assertRaises(SystemExit):
                m102.freeze(**paths, out=root / 'mv102-out-2', record_path=None, expected_sha256=None)

    def test_overlapping_paragraph_aligned_windowing_short_long_and_oversized_paragraph(self) -> None:
        tok = _FakeWhitespaceTokenizer()

        # 1. Short section (<= max_length): single window, exact marker parity with MV-97
        short_paras = [
            ['Alpha beta gamma.', 'Delta epsilon.'],
            ['Zeta eta theta.', 'Iota kappa.'],
        ]
        txt_short, spans_short = m102.format_paragraph_slice_with_spans(short_paras, [0, 1])
        txt_m97, spans_m97 = m97.format_section_with_spans(short_paras)
        self.assertEqual(txt_short, txt_m97)
        self.assertEqual(spans_short, spans_m97)

        res_short = m102.build_section_windows(tok, short_paras, max_length=32)
        self.assertEqual(res_short['n_windows'], 1)
        self.assertEqual(res_short['n_truncated_sentences'], 0)
        self.assertFalse(res_short['exceeded_2048'])
        self.assertEqual(
            res_short['windows'][0]['span_keys'],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
        )
        self.assertTrue(all(res_short['windows'][0]['valid_mask']))

        # 2. Multi-paragraph long section (> max_length): 1-paragraph overlap, 0 dropped sentences, averaged logits
        long_paras = [
            [f'p{p}s{s} w1 w2 w3.' for s in range(2)]
            for p in range(5)
        ]
        # Each paragraph has [P{k}] (1 tok) + 2 * 4 = 9 tokens. With [CLS]/[SEP] = 2 tokens:
        # 2 paragraphs = 2 + 18 = 20 tokens <= 22; 3 paragraphs = 2 + 27 = 29 > 22.
        res_long = m102.build_section_windows(tok, long_paras, max_length=22)
        self.assertGreater(res_long['n_windows'], 1)
        self.assertEqual(res_long['n_truncated_sentences'], 0)
        win_para_sets = [w['para_indices'] for w in res_long['windows']]
        # Expect exact 1-paragraph overlap: [0, 1], [1, 2], [2, 3], [3, 4]
        self.assertEqual(win_para_sets, [[0, 1], [1, 2], [2, 3], [3, 4]])
        for w in res_long['windows']:
            self.assertLessEqual(len(w['input_ids']), 22)
            self.assertTrue(all(w['valid_mask']))

        # Simulate per-window logits (window index + 0.1 * p_i + 0.01 * s_i) and verify averaging on overlapped paras
        expected_keys = [(p, s) for p in range(5) for s in range(2)]
        win_outputs = [
            (w['span_keys'], [float(w_idx) + 0.1 * p + 0.01 * s for (p, s) in w['span_keys']])
            for w_idx, w in enumerate(res_long['windows'])
        ]
        avg_logits, n_missing = m102.aggregate_window_logits(expected_keys, win_outputs)
        self.assertEqual(n_missing, 0)
        self.assertEqual(set(avg_logits), set(expected_keys))
        # Paragraph 0 appears only in window 0; paragraph 1 appears in windows 0 & 1 -> mean window idx = 0.5
        self.assertAlmostEqual(avg_logits[(0, 0)], 0.0, places=12)
        self.assertAlmostEqual(avg_logits[(1, 0)], 0.5 + 0.1, places=12)
        self.assertAlmostEqual(avg_logits[(2, 1)], 1.5 + 0.2 + 0.01, places=12)
        self.assertAlmostEqual(avg_logits[(4, 1)], 3.0 + 0.4 + 0.01, places=12)

        # 3. Single oversized paragraph exceeding max_length -> sentence-level fallback with 1-sentence overlap
        oversized_paras = [
            ['short p0 s0.', 'short p0 s1.'],
            [f'oversized s{s} t1 t2 t3.' for s in range(6)],
            ['short p2 s0.'],
        ]
        # Paragraph 1 has [P2] (1 tok) + 6 * 5 = 31 tokens + 2 special = 34 > 20.
        # Within max_length=20: [CLS] [P2] + 3 sentences (3*5=15) + [SEP] = 18 <= 20; 4 sentences = 23 > 20.
        res_over = m102.build_section_windows(tok, oversized_paras, max_length=20)
        self.assertEqual(res_over['n_truncated_sentences'], 0)
        for w in res_over['windows']:
            self.assertLessEqual(len(w['input_ids']), 20)
            self.assertTrue(all(w['valid_mask']))
        covered = {k for w in res_over['windows'] for k in w['span_keys']}
        expected_over = [(0, 0), (0, 1)] + [(1, s) for s in range(6)] + [(2, 0)]
        self.assertEqual(covered, set(expected_over))
        # Verify sentence-level 1-sentence overlap inside paragraph 1
        p1_windows = [w['span_keys'] for w in res_over['windows'] if w['para_indices'] == [1]]
        self.assertGreaterEqual(len(p1_windows), 2)
        for a, b in zip(p1_windows, p1_windows[1:]):
            self.assertEqual(a[-1], b[0])

        # 4. Single sentence alone exceeding max_length must fail closed
        impossible_paras = [[' '.join(f'w{i}' for i in range(30))]]
        with self.assertRaises(SystemExit):
            m102.build_section_windows(tok, impossible_paras, max_length=16)

    def test_assert_mv84_fold_match_all_3_seeds_24doc_map_and_mismatch_refusals(self) -> None:
        # 24-doc map where doc_23 has 0 eligible sections (active train/val docs = 23 docs)
        mv84_folds = {f'doc_{i:02d}': i % 5 for i in range(24)}
        active_docs = [f'doc_{i:02d}' for i in range(23)]
        for fold in range(5):
            tr_docs = [d for d in active_docs if mv84_folds[d] != fold]
            va_docs = [d for d in active_docs if mv84_folds[d] == fold]
            for seed in m102.MV84_INIT_SEEDS:
                meta = {
                    'fold': fold,
                    'arm': 'shared',
                    'seed': seed,
                    'plan_sha256': 'plan-abc',
                    'weights_sha256': f'w-{fold}-{seed}',
                }
                m102.assert_mv84_fold_match(
                    fold=fold,
                    train_docs=tr_docs,
                    val_docs=va_docs,
                    mv84_fold_of_doc=mv84_folds,
                    ckpt_meta=meta,
                    fold_of_doc=dict(mv84_folds),
                    expected_seed=seed,
                    expected_plan_sha256='plan-abc',
                    expected_weights_sha256=f'w-{fold}-{seed}',
                )

        # Mismatch refusals
        tr0 = [d for d in active_docs if mv84_folds[d] != 0]
        va0 = [d for d in active_docs if mv84_folds[d] == 0]
        good_meta = {
            'fold': 0, 'arm': 'shared', 'seed': 84002,
            'plan_sha256': 'plan-abc', 'weights_sha256': 'w-0-84002',
        }
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0, va0, mv84_folds, good_meta, expected_seed=84001,
            )
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0, va0, mv84_folds, {**good_meta, 'fold': 1}, expected_seed=84002,
            )
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0, va0, mv84_folds, {**good_meta, 'arm': 'separate'}, expected_seed=84002,
            )
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0, va0, mv84_folds, good_meta, expected_seed=84002, expected_plan_sha256='wrong',
            )
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0, va0, mv84_folds, good_meta, expected_seed=84002, expected_weights_sha256='wrong',
            )
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0 + [va0[0]], va0, mv84_folds, good_meta, expected_seed=84002,
            )
        bad_full_map = dict(mv84_folds)
        bad_full_map['doc_23'] = (bad_full_map['doc_23'] + 1) % 5
        with self.assertRaises(SystemExit):
            m102.assert_mv84_fold_match(
                0, tr0, va0, mv84_folds, good_meta, fold_of_doc=bad_full_map, expected_seed=84002,
            )

    def test_extract_mv84_encoder_state_dict_ignores_20_heads_and_refuses_bad_keys(self) -> None:
        expected_enc = {f'layers.{i}.weight' for i in range(170)}
        raw_state = {f'encoder.{k}': i for i, k in enumerate(sorted(expected_enc))}
        for h_i in range(20):
            raw_state[f'heads.head_{h_i}.weight'] = -h_i

        enc_state, ignored = m102.extract_mv84_encoder_state_dict(raw_state, expected_enc)
        self.assertEqual(set(enc_state), expected_enc)
        self.assertEqual(len(ignored), 20)

        # Missing key refusal
        missing_raw = {k: v for k, v in raw_state.items() if k != 'encoder.layers.0.weight'}
        with self.assertRaises(SystemExit):
            m102.extract_mv84_encoder_state_dict(missing_raw, expected_enc)

        # Unexpected encoder key refusal
        extra_enc = dict(raw_state)
        extra_enc['encoder.extra.weight'] = 999
        with self.assertRaises(SystemExit):
            m102.extract_mv84_encoder_state_dict(extra_enc, expected_enc)

        # Unknown prefix refusal
        unknown_raw = dict(raw_state)
        unknown_raw['classifier.weight'] = 123
        with self.assertRaises(SystemExit):
            m102.extract_mv84_encoder_state_dict(unknown_raw, expected_enc)

    def test_end_to_end_synthetic_evaluate_with_stratified_2048_diagnostic_and_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_eval_fixture(root)
            common = {
                'out': fx['out'],
                'mv84_dir': fx['mv84_dir'],
                'mv91_results_path': fx['mv91_results_path'],
                'mv94_dir': fx['mv94_dir'],
                'mv97_dir': fx['mv97_dir'],
                'mv99_dir': fx['mv99_dir'],
                'units_path': fx['units_path'],
                'vectors_dir': fx['vectors_dir'],
                'model_dir': fx['model_dir'],
                'record_path': fx['record_path'],
                'expected_sha256': None,
            }

            res = m102.evaluate(**common, bootstrap_draws=50, check_parity=True)
            self.assertTrue(res['parity_check']['ok'])
            self.assertGreater(res['parity_check']['checked_fields'], 0)
            self.assertLessEqual(res['parity_check']['max_abs_diff'], m102.PARITY_ATOL)

            expected_arms = {
                'fast_bge_centred_loo',
                'slow_gemma_score',
                'mv97_trained_modernbert_base',
                'mv97_hybrid_trained_bge_oof',
                'mv99_mv84_init_modernbert_large',
                'mv99_hybrid_mv84_large_bge_oof',
                'mv99_hybrid_mv84_large_mv97_bge_oof',
                'mv102_longctx_large_s1',
                'mv102_longctx_large_ens3',
                'hybrid_mv102_bge_oof',
                'hybrid_mv102_mv97_bge_oof',
            }
            self.assertEqual(set(res['arms']), expected_arms)
            self.assertIn('mv102_longctx_large_ens3_minus_mv102_longctx_large_s1', res['paired_diffs'])
            self.assertIn('mv102_longctx_large_s1_minus_mv99_mv84_init_modernbert_large', res['paired_diffs'])

            # Stratified >2048 vs <=2048 diagnostic
            strat = res['stratified_2048_diagnostic']
            self.assertIn('exceeded_2048', strat)
            self.assertIn('within_2048', strat)
            self.assertGreater(strat['exceeded_2048']['n_items'], 0)
            self.assertGreater(strat['within_2048']['n_items'], 0)
            self.assertEqual(
                strat['exceeded_2048']['n_items'] + strat['within_2048']['n_items'],
                res['n_total'],
            )
            for key in ('exceeded_2048', 'within_2048'):
                self.assertIn('mv99_mv84_init_modernbert_large', strat[key]['arms'])
                self.assertIn('mv102_longctx_large_s1', strat[key]['arms'])
                self.assertIn('mv102_longctx_large_ens3', strat[key]['arms'])
                self.assertIn('mv102_s1_minus_mv99_pr_auc', strat[key]['deltas'])
                self.assertIn('mv102_ens3_minus_mv99_pr_auc', strat[key]['deltas'])

            self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_k1_only')

            # Refusal on n_eval_truncated_sentences > 0 in fit_summary.json
            fs_path = fx['out'] / 'fit_summary.json'
            fs_orig = json.loads(fs_path.read_text(encoding='utf-8'))
            _write_json(fs_path, {**fs_orig, 'n_eval_truncated_sentences': 1})
            with self.assertRaises(SystemExit):
                m102.evaluate(**common, bootstrap_draws=20, check_parity=True)
            _write_json(fs_path, fs_orig)

            # Refusal on parity mismatch
            mv99_res_path = fx['mv99_dir'] / 'results.json'
            mv99_orig = json.loads(mv99_res_path.read_text(encoding='utf-8'))
            tampered_mv99 = json.loads(json.dumps(mv99_orig))
            tampered_mv99['arms']['mv84_init_modernbert_large']['pr_auc']['figure'] += 0.05
            _write_json(mv99_res_path, tampered_mv99)
            # Re-freeze so verify_freeze passes, isolating parity check failure
            m102.freeze(
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv94_dir=fx['mv94_dir'],
                mv97_dir=fx['mv97_dir'],
                mv99_dir=fx['mv99_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                model_dir=fx['model_dir'],
                out=root / 'out-parity-fail',
                record_path=None,
                expected_sha256=None,
            )
            ver2 = m102.verify_freeze(
                out=root / 'out-parity-fail',
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv94_dir=fx['mv94_dir'],
                mv97_dir=fx['mv97_dir'],
                mv99_dir=fx['mv99_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                model_dir=fx['model_dir'],
                record_path=None,
                expected_sha256=None,
            )
            (root / 'out-parity-fail' / 'oof_predictions.npz').write_bytes(
                (fx['out'] / 'oof_predictions.npz').read_bytes(),
            )
            _write_json(
                root / 'out-parity-fail' / 'fit_summary.json',
                {**fs_orig, 'freeze_sha256': ver2['freeze_sha256']},
            )
            lat_orig = json.loads((fx['out'] / 'latency.json').read_text(encoding='utf-8'))
            _write_json(
                root / 'out-parity-fail' / 'latency.json',
                {**lat_orig, 'freeze_sha256': ver2['freeze_sha256']},
            )
            with self.assertRaises(SystemExit):
                m102.evaluate(
                    **{**common, 'out': root / 'out-parity-fail', 'record_path': None},
                    bootstrap_draws=20,
                    check_parity=True,
                )

    def test_evaluate_verdicts_all_branches_and_fail_closed_latency(self) -> None:
        def _arm(p50: float, r50: float, ff50: float) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _diff(pr_lo: float, r1ff_lo: float = -0.05) -> dict:
            return {
                'delta_pr_auc': {'ci_lo': pr_lo},
                'delta_recall_at_1ff': {'ci_lo': r1ff_lo},
            }

        base_arms = {
            'mv102_longctx_large_s1': _arm(0.40, 0.50, 4.0),
            'mv102_longctx_large_ens3': _arm(0.45, 0.50, 3.5),
            'hybrid_mv102_bge_oof': _arm(0.50, 0.50, 2.5),
            'hybrid_mv102_mv97_bge_oof': _arm(0.55, 0.50, 2.0),
        }
        base_diffs = {
            'mv102_longctx_large_s1_minus_mv99_hybrid_mv84_large_mv97_bge_oof': _diff(-0.02),
            'mv102_longctx_large_ens3_minus_mv99_hybrid_mv84_large_mv97_bge_oof': _diff(-0.01),
            'hybrid_mv102_bge_oof_minus_mv99_hybrid_mv84_large_mv97_bge_oof': _diff(-0.01),
            'hybrid_mv102_mv97_bge_oof_minus_mv99_hybrid_mv84_large_mv97_bge_oof': _diff(-0.01),
            'mv102_longctx_large_s1_minus_mv99_mv84_init_modernbert_large': _diff(-0.01),
            'mv102_longctx_large_ens3_minus_mv102_longctx_large_s1': _diff(-0.01),
            'mv102_longctx_large_ens3_minus_mv99_mv84_init_modernbert_large': _diff(-0.01),
        }
        lat_both_ok = {'k1_median_ms_per_section': 30.0, 'k3_median_ms_per_section': 90.0}
        lat_k1_only = {'k1_median_ms_per_section': 45.0, 'k3_median_ms_per_section': 135.0}
        lat_above = {'k1_median_ms_per_section': 110.0, 'k3_median_ms_per_section': 330.0}

        # 1. No gain + latency both under 100ms
        v0 = m102.evaluate_verdicts(base_arms, base_diffs, lat_both_ok)
        self.assertEqual(v0['mv102_placement_g05_verdict'], 'no_gain_over_mv99_hybrid')
        self.assertEqual(v0['mv102_longctx_multiseed_verdict'], 'no_gain_over_mv99_standalone')
        self.assertEqual(v0['trained_latency_viability_verdict'], 'under_100ms_k1_and_k3')

        # 2. Beats mv99 hybrid via delta_recall_at_1ff + longctx_or_multiseed_helps_alone + k1 only
        d2 = dict(base_diffs)
        d2['hybrid_mv102_bge_oof_minus_mv99_hybrid_mv84_large_mv97_bge_oof'] = _diff(-0.01, r1ff_lo=0.02)
        d2['mv102_longctx_large_ens3_minus_mv99_mv84_init_modernbert_large'] = _diff(0.03)
        v2 = m102.evaluate_verdicts(base_arms, d2, lat_k1_only)
        self.assertEqual(v2['mv102_placement_g05_verdict'], 'beats_mv99_hybrid_below_g05_bar')
        self.assertEqual(v2['mv102_longctx_multiseed_verdict'], 'longctx_or_multiseed_helps_alone')
        self.assertEqual(v2['trained_latency_viability_verdict'], 'under_100ms_k1_only')

        # 3. Rescues G-05 bar + longctx_and_multiseed_both_help + above 100ms
        a3 = dict(base_arms)
        a3['hybrid_mv102_mv97_bge_oof'] = _arm(0.72, 0.51, 0.95)
        d3 = dict(base_diffs)
        d3['mv102_longctx_large_s1_minus_mv99_mv84_init_modernbert_large'] = _diff(0.04)
        d3['mv102_longctx_large_ens3_minus_mv102_longctx_large_s1'] = _diff(0.02)
        v3 = m102.evaluate_verdicts(a3, d3, lat_above)
        self.assertEqual(v3['mv102_placement_g05_verdict'], 'rescues_placement_to_g05_bar')
        self.assertEqual(v3['mv102_longctx_multiseed_verdict'], 'longctx_and_multiseed_both_help')
        self.assertEqual(v3['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 4. Fail-closed latency validation for BOTH k1 and k3
        bad_vals: list[object] = [None, float('nan'), float('inf'), float('-inf'), 0.0, -1.5, True, False, '42.0']
        for bad in bad_vals:
            with self.assertRaises(ValueError):
                m102.evaluate_verdicts(
                    base_arms, base_diffs, {'k1_median_ms_per_section': bad, 'k3_median_ms_per_section': 50.0},
                )
            with self.assertRaises(ValueError):
                m102.evaluate_verdicts(
                    base_arms, base_diffs, {'k1_median_ms_per_section': 50.0, 'k3_median_ms_per_section': bad},
                )


if __name__ == '__main__':
    unittest.main()
