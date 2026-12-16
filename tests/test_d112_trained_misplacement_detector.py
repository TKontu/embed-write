"""Tests for MV-97: D-112 Self-Supervised Trained Cross-Paragraph Misplacement Detector (ModernBERT-base)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_trained_misplacement_detector as m97


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')


def _make_synthetic_upstream_files(root: Path) -> dict[str, Path]:
    """Create minimal dummy upstream files for raw-byte freeze/verify-freeze testing."""
    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv94 = root / 'mv94'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_base'

    for d in (mv84, mv91, mv94, units.parent, vecs, model):
        d.mkdir(parents=True, exist_ok=True)

    # Deliberately put invalid JSON/NPY bytes in upstream files to prove freeze NEVER parses them!
    for name in m97.MV84_FILES:
        (mv84 / name).write_bytes(f'RAW-MV84-{name}-NOT-JSON'.encode('utf-8'))
    (mv91 / 'results.json').write_bytes(b'RAW-MV91-NOT-JSON')
    for name in m97.MV94_FILES:
        (mv94 / name).write_bytes(f'RAW-MV94-{name}-NOT-JSON'.encode('utf-8'))
    units.write_bytes(b'RAW-UNITS-NOT-JSONL')
    (vecs / 'vectors-sentence.npy').write_bytes(b'RAW-NPY-NOT-A-VALID-ARRAY')
    (vecs / 'vectors-sentence.json').write_bytes(b'RAW-VECS-META-NOT-JSON')
    for name in m97.MODERNBERT_FILES:
        (model / name).write_bytes(f'RAW-MODERNBERT-{name}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv94_dir': mv94,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
    }


def _make_eval_fixture(root: Path, *, n_docs: int = 10, n_folds: int = 5) -> dict:
    """Build a synthetic 5-fold multi-paragraph dataset with mv91/mv94 parity fixtures and OOF predictions."""
    rng = np.random.default_rng(12345)
    all_docs = [f'doc_{i:02d}' for i in range(n_docs)]
    fold_of_doc = {d: i % n_folds for i, d in enumerate(all_docs)}

    # Build 20 items per doc: 2 positives + 18 negatives (200 total items)
    meta_items: list[dict] = []
    pa_journal: list[dict] = []
    bge_list: list[float] = []
    trained_list: list[float] = []
    y_list: list[int] = []
    fold_list: list[int] = []
    doc_list: list[str] = []

    for d_i, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        for s_i in range(20):
            y_val = 1 if s_i < 2 else 0
            item_id = f'A_sec{d_i:04d}_{"pos" if y_val else "neg"}_{s_i:02d}'
            bge_val = float(rng.normal(1.2 if y_val else -0.2, 0.8))
            trained_val = float(rng.normal(2.5 if y_val else -1.5, 0.7))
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
            trained_list.append(trained_val)
            y_list.append(y_val)
            fold_list.append(fold)
            doc_list.append(doc)

    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv94 = root / 'mv94'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_base'
    out = root / 'out'
    rec = root / 'prereg.json'

    for d in (mv84, mv91, mv94, units.parent, vecs, model, out):
        d.mkdir(parents=True, exist_ok=True)
    for name in m97.MV84_FILES:
        (mv84 / name).write_bytes(f'SYNTH-MV84-{name}'.encode('utf-8'))
    units.write_bytes(b'SYNTH-UNITS')
    (vecs / 'vectors-sentence.npy').write_bytes(b'SYNTH-NPY')
    (vecs / 'vectors-sentence.json').write_bytes(b'SYNTH-VECS-META')
    for name in m97.MODERNBERT_FILES:
        (model / name).write_bytes(f'SYNTH-MODEL-{name}'.encode('utf-8'))

    # Compute exact reference fast_bge and slow_gemma metrics for mv91/mv94 parity fixtures
    from experiments import d112_5x_g05_operational_discovery as g05
    from experiments import d112_5x_g05_operational_rescue as rescue

    bge_arr = np.asarray(bge_list, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.int8)
    folds_arr = np.asarray(fold_list, dtype=np.int64)
    pa_by_id = {r['item_id']: r['parsed'] for r in pa_journal}
    slow_raw = np.zeros(len(meta_items), dtype=np.float64)
    for idx, m in enumerate(meta_items):
        if m['in_funnel']:
            slow_raw[idx] = float(pa_by_id[m['item_id']]['score']) / 5.0
    slow_tiebroken = slow_raw + m97.SLOW_TIEBREAK_EPS * g05._sigmoid(bge_arr)

    ref_bge = rescue.evaluate_oof_operational_metrics_safe(
        bge_arr, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m97.BOOT_SEED,
    )
    ref_slow = rescue.evaluate_oof_operational_metrics_safe(
        slow_tiebroken, y_arr, doc_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=n_folds, bootstrap_draws=50, bootstrap_seed=m97.BOOT_SEED,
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

    # Freeze first (no expected_sha256 pin since synthetic)
    m97.freeze(
        mv84_dir=mv84,
        mv91_results_path=mv91 / 'results.json',
        mv94_dir=mv94,
        units_path=units,
        vectors_dir=vecs,
        model_dir=model,
        out=out,
        record_path=rec,
        expected_sha256=None,
    )
    ver = m97.verify_freeze(
        out=out,
        mv84_dir=mv84,
        mv91_results_path=mv91 / 'results.json',
        mv94_dir=mv94,
        units_path=units,
        vectors_dir=vecs,
        model_dir=model,
        record_path=rec,
        expected_sha256=None,
    )

    trained_logits = np.asarray(trained_list, dtype=np.float64)
    trained_probs = g05._sigmoid(trained_logits)
    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in meta_items]),
        logits=trained_logits,
        probs=trained_probs,
        y=y_arr,
        folds=folds_arr,
        bge_centred_loo=bge_arr,
        doc_ids=np.asarray(doc_list),
    )
    _write_json(out / 'fit_summary.json', {
        'row': m97.ROW,
        'gate': m97.GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'zero_doc_leakage_verified': True,
        'n_items': len(meta_items),
        'n_folds': n_folds,
        'n_truncated_sections': 0,
        'n_truncated_sentences': 0,
    })
    _write_json(out / 'latency.json', {
        'row': m97.ROW,
        'gate': m97.GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'n_warmup': 10,
        'n_sections': 246,
        'batch_size': 1,
        'median_ms_per_section': 18.5,
        'p95_ms_per_section': 34.2,
        'mean_ms_per_section': 20.1,
        'share_sections_under_100ms': 1.0,
        'peak_vram_mb': 1420.0,
    })

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv94_dir': mv94,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
        'out': out,
        'record_path': rec,
        'freeze_sha256': ver['freeze_sha256'],
    }


class TestD112TrainedMisplacementDetector(unittest.TestCase):
    def test_step1_blindness_hashes_raw_bytes_only_and_forbids_np_load_or_json_parse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv97-out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = m97.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertFalse(frz['model_weights_loaded'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['upstream_contents_read'])
            self.assertFalse(frz['mv91_results_parsed'])
            self.assertFalse(frz['mv94_results_parsed'])
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(
                set(frz['upstream_sha256']),
                {'mv84', 'mv91', 'mv94', 'v3_units', 'v3_vectors', 'modernbert_base'},
            )
            self.assertEqual(len(frz['upstream_sha256']['mv84']), 5)
            self.assertEqual(len(frz['upstream_sha256']['mv94']), 3)
            self.assertEqual(len(frz['upstream_sha256']['modernbert_base']), 5)

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in verify-freeze')):
                ver = m97.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])

    def test_verify_freeze_tamper_detection_and_missing_model_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv97-out'
            rec = root / 'prereg.json'

            m97.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            # Extra Step-2 file in out dir must fail verify_freeze when allow_step2_outputs=False
            extra = out / 'fit_summary.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m97.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            extra.unlink()

            # Tampering an upstream model weight file must fail closed
            model_bin = paths['model_dir'] / 'model.safetensors'
            orig_bytes = model_bin.read_bytes()
            model_bin.write_bytes(orig_bytes + b'TAMPER')
            with self.assertRaises(SystemExit):
                m97.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            model_bin.write_bytes(orig_bytes)

            # Tampering preregistration record must fail closed
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['cloud_spend_usd'] = 1.0
            _write_json(rec, rec_obj)
            with self.assertRaises(SystemExit):
                m97.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # Missing model file during freeze must fail closed
            model_bin.unlink()
            with self.assertRaises(SystemExit):
                m97.freeze(**paths, out=root / 'mv97-out-2', record_path=None, expected_sha256=None)

    def test_zero_doc_leakage_fold_split_assertion(self) -> None:
        m97.assert_zero_doc_leakage(['d1', 'd2', 'd3'], ['d4', 'd5'])
        with self.assertRaises(SystemExit):
            m97.assert_zero_doc_leakage(['d1', 'd2'], ['d2', 'd3'])
        with self.assertRaises(SystemExit):
            m97.assert_zero_doc_leakage([], ['d1'])

    def test_synthetic_swap_generator_invariants_and_determinism(self) -> None:
        sections = [
            {
                'doc': 'doc_a',
                'section': 'sec_1',
                'fold': 0,
                'paragraphs': [
                    ['A0.', 'A1.', 'A2.'],
                    ['B0.', 'B1.'],
                    ['C0.', 'C1.'],
                ],
                'eligible_para_ids': [0, 1, 2],
            },
            {
                'doc': 'doc_b',
                'section': 'sec_2',
                'fold': 1,
                'paragraphs': [
                    ['X0.', 'X1.'],
                    ['Y0.', 'Y1.', 'Y2.'],
                ],
                'eligible_para_ids': [0, 1],
            },
        ]
        # Fold 0 held out -> only fold != 0 (doc_b) may appear!
        ex1 = m97.generate_synthetic_training_examples(
            sections, held_out_fold=0, epoch=0, seed=97000, moves_per_section=2, include_unperturbed=True,
        )
        ex2 = m97.generate_synthetic_training_examples(
            sections, held_out_fold=0, epoch=0, seed=97000, moves_per_section=2, include_unperturbed=True,
        )
        self.assertEqual(ex1, ex2)
        self.assertTrue(all(ex['doc'] == 'doc_b' for ex in ex1))
        self.assertTrue(all(ex['fold'] != 0 for ex in ex1))
        # 1 training section * (2 perturbed + 1 unperturbed) = 3 examples
        self.assertEqual(len(ex1), 3)

        n_pert = sum(1 for ex in ex1 if ex['is_perturbed'])
        n_unpert = sum(1 for ex in ex1 if not ex['is_perturbed'])
        self.assertEqual(n_pert, 2)
        self.assertEqual(n_unpert, 1)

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

    def test_sentence_span_formatting_and_mean_pooling_alignment(self) -> None:
        paragraphs = [
            ['First sentence.', 'Second sentence.'],
            ['Third sentence.', 'Fourth sentence.'],
        ]
        text, char_spans = m97.format_section_with_spans(paragraphs)
        self.assertIn('[P1]', text)
        self.assertIn('[P2]', text)
        self.assertEqual(len(char_spans), 4)
        for (p_i, s_i, start, end) in char_spans:
            self.assertEqual(text[start:end], paragraphs[p_i][s_i])

        # Simulate character-level offset_mapping (CLS + one token per word + SEP)
        offsets: list[tuple[int, int]] = [(0, 0)]
        pos = 0
        for tok in text.split(' '):
            idx = text.index(tok, pos)
            offsets.append((idx, idx + len(tok)))
            pos = idx + len(tok)
        offsets.append((0, 0))

        tok_spans, valid_mask, n_trunc = m97.map_char_spans_to_token_spans(char_spans, offsets)
        self.assertEqual(n_trunc, 0)
        self.assertEqual(valid_mask, [True, True, True, True])
        self.assertEqual(len(tok_spans), 4)
        # Each sentence has 2 words -> each span covers exactly 2 tokens and excludes [P1]/[P2]
        for (t0, t1) in tok_spans:
            self.assertEqual(t1 - t0, 2)

        # Verify numpy mean pooling matches exact token averages
        hidden = np.arange(len(offsets) * 3, dtype=np.float64).reshape(len(offsets), 3)
        pooled = m97.pool_sentence_spans_numpy(hidden, tok_spans)
        self.assertEqual(pooled.shape, (4, 3))
        for i, (t0, t1) in enumerate(tok_spans):
            np.testing.assert_allclose(pooled[i], hidden[t0:t1].mean(axis=0))

    def test_map_char_spans_valid_mask_excludes_truncated_and_empty_sentences(self) -> None:
        paragraphs = [
            ['Alpha one.', '', 'Beta two.'],
            ['Gamma three.', 'Delta four.'],
        ]
        text, char_spans = m97.format_section_with_spans(paragraphs)
        # Build word offsets covering only through "Beta two." (truncating paragraph 2)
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

        tok_spans, valid_mask, n_trunc = m97.map_char_spans_to_token_spans(char_spans, offsets)
        self.assertEqual(len(tok_spans), 5)
        self.assertEqual(valid_mask, [True, False, True, False, False])
        self.assertEqual(n_trunc, 3)

        last_valid_tok = len(offsets) - 2
        for idx, is_valid in enumerate(valid_mask):
            if not is_valid:
                self.assertEqual(tok_spans[idx], (last_valid_tok, last_valid_tok + 1))

        # Also verify _tokenize_section_for_torch propagates valid_mask & n_trunc
        def _fake_tokenizer(inp: str, **kwargs: object) -> dict:
            max_len = int(kwargs['max_length'])
            kept = offsets[:max_len]
            return {
                'input_ids': list(range(len(kept))),
                'attention_mask': [1] * len(kept),
                'offset_mapping': kept,
            }

        in_ids, attn, spans2, vmask2, skeys2, n_tr2 = m97._tokenize_section_for_torch(
            _fake_tokenizer, paragraphs, max_length=len(offsets),
        )
        self.assertEqual(len(in_ids), len(offsets))
        self.assertEqual(len(attn), len(offsets))
        self.assertEqual(spans2, tok_spans)
        self.assertEqual(vmask2, [True, False, True, False, False])
        self.assertEqual(skeys2, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)])
        self.assertEqual(n_tr2, 3)

    def test_build_eligible_sections_and_eval_items_real_mv84_plan_schema(self) -> None:
        from experiments import d112_5x_g05_operational_discovery as g05

        roles = [
            'claim', 'evidence', 'background', 'method', 'result',
            'discussion', 'conclusion', 'transition', 'other',
        ]
        marks = list(g05.PASSING_MARKS) + ['mark_extra_a', 'mark_extra_b']
        self.assertEqual(len(roles), 9)
        self.assertEqual(len(marks), 9)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mv84 = root / 'mv84'
            units = root / 'units' / 'units-sentence.jsonl'
            vecs = root / 'vectors'
            mv84.mkdir(parents=True, exist_ok=True)
            vecs.mkdir(parents=True, exist_ok=True)

            # Real mv84/plan.json schema: roles, marks, active_heads (NO head_classes or heads keys!)
            _write_json(mv84 / 'plan.json', {
                'roles': roles,
                'marks': marks,
                'active_heads': ['role', *marks],
            })

            sec_rows: list[dict] = []
            tbl_rows: list[dict] = []
            unit_rows: list[dict] = []
            rng = np.random.default_rng(77)

            for d_i, doc in enumerate(('doc_00', 'doc_01')):
                sec = 'sec_1'
                paras = [
                    [f'Doc {d_i} para 0 sent 0 unique.', f'Doc {d_i} para 0 sent 1 unique.'],
                    [f'Doc {d_i} para 1 sent 0 unique.', f'Doc {d_i} para 1 sent 1 unique.'],
                ]
                sec_rows.append({
                    'doc': doc,
                    'section': sec,
                    'paragraphs': [{'frame': p} for p in paras],
                })
                local_sent = 0
                for p in paras:
                    for text in p:
                        unit_rows.append({'doc_id': doc, 'text': text})
                        tbl_rows.append({
                            'doc': doc,
                            'section': sec,
                            'sentence': local_sent,
                            'fold': d_i,
                            'use': 'main',
                            'counts': True,
                            'role': {'A': 'claim', 'B': 'claim'},
                            'marks': {m: {'A': 'no', 'B': 'no'} for m in marks},
                        })
                        local_sent += 1

            _write_jsonl(mv84 / 'sections_compat.jsonl', sec_rows)
            _write_jsonl(mv84 / 'table_compat.jsonl', tbl_rows)
            _write_jsonl(units, unit_rows)

            n_total_sents = len(unit_rows)
            raw_vecs = rng.normal(0.0, 1.0, size=(n_total_sents, 8)).astype(np.float32)
            raw_vecs /= np.linalg.norm(raw_vecs, axis=1, keepdims=True)
            np.save(vecs / 'vectors-sentence.npy', raw_vecs)

            pred_arrays: dict[str, np.ndarray] = {
                'shared__role': np.full((2, n_total_sents, 9), 1.0 / 9.0, dtype=np.float64),
            }
            for m in marks:
                pred_arrays[f'shared__{m}'] = np.full((2, n_total_sents, 2), 0.5, dtype=np.float64)
            np.savez(mv84 / 'predictions.npz', **pred_arrays)

            eligible_sections, eval_items, all_docs, fold_of_doc = (
                m97._build_eligible_sections_and_eval_items(mv84, units, vecs)
            )
            self.assertEqual(all_docs, ['doc_00', 'doc_01'])
            self.assertEqual(fold_of_doc, {'doc_00': 0, 'doc_01': 1})
            self.assertEqual(len(eligible_sections), 2)
            for sec_obj in eligible_sections:
                self.assertEqual(sec_obj['eligible_para_ids'], [0, 1])
                self.assertEqual(len(sec_obj['paragraphs']), 2)
            # 2 sections * (4 unperturbed negatives + 1 planted positive) = 10 eval items
            self.assertEqual(len(eval_items), 10)
            self.assertEqual(sum(it['y'] for it in eval_items), 2)
            self.assertEqual(sum(1 - it['y'] for it in eval_items), 8)

    def test_evaluate_oof_logistic_bootstrap_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_eval_fixture(Path(td), n_docs=10, n_folds=5)
            res = m97.evaluate(
                out=fx['out'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv94_dir=fx['mv94_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                model_dir=fx['model_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
                bootstrap_draws=50,
                check_parity=True,
            )
            self.assertTrue(res['parity_check']['ok'])
            self.assertLessEqual(res['parity_check']['max_abs_diff'], m97.PARITY_ATOL)
            self.assertEqual(
                set(res['arms']),
                {'fast_bge_centred_loo', 'slow_gemma_score', 'trained_modernbert_base', 'hybrid_trained_bge_oof'},
            )
            self.assertIn('trained_modernbert_base_minus_fast_bge_centred_loo', res['paired_diffs'])
            self.assertIn('hybrid_trained_bge_oof_minus_fast_bge_centred_loo', res['paired_diffs'])
            self.assertIn('trained_modernbert_base_minus_slow_gemma_score', res['paired_diffs'])
            self.assertIn('hybrid_trained_bge_oof_minus_slow_gemma_score', res['paired_diffs'])
            self.assertIn('hybrid_trained_bge_oof_minus_trained_modernbert_base', res['paired_diffs'])
            self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_per_section')
            self.assertTrue((fx['out'] / 'results.json').is_file())

    def test_evaluate_verdicts_all_branches_and_fail_closed_latency(self) -> None:
        def _arm(p50: float, r50: float, ff50: float) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _diff(pr_lo: float, r1_lo: float) -> dict:
            return {
                'delta_pr_auc': {'ci_lo': pr_lo},
                'delta_recall_at_1ff': {'ci_lo': r1_lo},
            }

        def _make_payload(
            *,
            tr_arm: dict,
            hy_arm: dict,
            tr_vs_bge: dict,
            hy_vs_bge: dict,
            tr_vs_gemma: dict,
            hy_vs_gemma: dict,
            hy_vs_tr: dict,
            median_ms: object = 25.0,
            p95_ms: object = 45.0,
        ) -> tuple[dict, dict, dict]:
            arms = {
                'fast_bge_centred_loo': _arm(0.30, 0.50, 4.0),
                'slow_gemma_score': _arm(0.45, 0.50, 2.5),
                'trained_modernbert_base': tr_arm,
                'hybrid_trained_bge_oof': hy_arm,
            }
            diffs = {
                'trained_modernbert_base_minus_fast_bge_centred_loo': tr_vs_bge,
                'hybrid_trained_bge_oof_minus_fast_bge_centred_loo': hy_vs_bge,
                'trained_modernbert_base_minus_slow_gemma_score': tr_vs_gemma,
                'hybrid_trained_bge_oof_minus_slow_gemma_score': hy_vs_gemma,
                'hybrid_trained_bge_oof_minus_trained_modernbert_base': hy_vs_tr,
            }
            lat = {'median_ms_per_section': median_ms, 'p95_ms_per_section': p95_ms}
            return arms, diffs, lat

        # 1. Rescues to G-05 bar + hybrid beats both + under 100ms
        v1 = m97.evaluate_verdicts(*_make_payload(
            tr_arm=_arm(0.60, 0.50, 1.5),
            hy_arm=_arm(0.75, 0.52, 0.8),
            tr_vs_bge=_diff(0.05, 0.05),
            hy_vs_bge=_diff(0.10, 0.10),
            tr_vs_gemma=_diff(0.01, 0.01),
            hy_vs_gemma=_diff(0.05, 0.05),
            hy_vs_tr=_diff(0.02, 0.02),
            median_ms=42.0,
        ))
        self.assertEqual(v1['trained_placement_g05_verdict'], 'rescues_placement_to_g05_bar')
        self.assertEqual(v1['hybrid_bge_gain_verdict'], 'hybrid_beats_both_components')
        self.assertEqual(v1['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 2. Beats BGE and Gemma below G-05 bar + trained alone sufficient + above 100ms
        v2 = m97.evaluate_verdicts(*_make_payload(
            tr_arm=_arm(0.60, 0.50, 1.5),
            hy_arm=_arm(0.58, 0.50, 1.6),
            tr_vs_bge=_diff(0.05, 0.04),
            hy_vs_bge=_diff(0.04, 0.03),
            tr_vs_gemma=_diff(0.02, 0.01),
            hy_vs_gemma=_diff(-0.01, -0.01),
            hy_vs_tr=_diff(-0.02, -0.02),
            median_ms=125.0,
        ))
        self.assertEqual(v2['trained_placement_g05_verdict'], 'beats_bge_and_gemma_below_g05_bar')
        self.assertEqual(v2['hybrid_bge_gain_verdict'], 'trained_alone_sufficient')
        self.assertEqual(v2['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 3. Beats BGE only below G-05 bar + bge dominates or mixed
        v3 = m97.evaluate_verdicts(*_make_payload(
            tr_arm=_arm(0.45, 0.50, 2.0),
            hy_arm=_arm(0.46, 0.50, 1.9),
            tr_vs_bge=_diff(-0.01, 0.01),
            hy_vs_bge=_diff(0.02, 0.02),
            tr_vs_gemma=_diff(-0.05, -0.05),
            hy_vs_gemma=_diff(-0.03, -0.03),
            hy_vs_tr=_diff(-0.01, -0.01),
            median_ms=100.0,
        ))
        self.assertEqual(v3['trained_placement_g05_verdict'], 'beats_bge_only_below_g05_bar')
        self.assertEqual(v3['hybrid_bge_gain_verdict'], 'bge_dominates_or_mixed')
        self.assertEqual(v3['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 4. Fails to beat BGE
        v4 = m97.evaluate_verdicts(*_make_payload(
            tr_arm=_arm(0.25, 0.50, 5.0),
            hy_arm=_arm(0.29, 0.50, 4.1),
            tr_vs_bge=_diff(-0.05, -0.05),
            hy_vs_bge=_diff(-0.01, -0.01),
            tr_vs_gemma=_diff(-0.10, -0.10),
            hy_vs_gemma=_diff(-0.08, -0.08),
            hy_vs_tr=_diff(0.02, 0.02),
            median_ms=50.0,
        ))
        self.assertEqual(v4['trained_placement_g05_verdict'], 'fails_to_beat_bge')
        self.assertEqual(v4['hybrid_bge_gain_verdict'], 'bge_dominates_or_mixed')

        # 5. Fail-closed on None / NaN / inf / non-positive / bool latency
        for bad_val in (None, float('nan'), float('inf'), -5.0, 0.0, True, 'fast'):
            with self.assertRaises((ValueError, SystemExit)):
                m97.evaluate_verdicts(*_make_payload(
                    tr_arm=_arm(0.25, 0.50, 5.0),
                    hy_arm=_arm(0.29, 0.50, 4.1),
                    tr_vs_bge=_diff(-0.05, -0.05),
                    hy_vs_bge=_diff(-0.01, -0.01),
                    tr_vs_gemma=_diff(-0.10, -0.10),
                    hy_vs_gemma=_diff(-0.08, -0.08),
                    hy_vs_tr=_diff(0.02, 0.02),
                    median_ms=bad_val,
                ))


if __name__ == '__main__':
    unittest.main()
