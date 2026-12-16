"""Tests for MV-98: D-112 Self-Supervised Trained Section-Level Missing-Move Detector (ModernBERT-base)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_trained_missing_move_detector as m98


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')


def _make_synthetic_upstream_files(root: Path) -> dict[str, Path]:
    """Create minimal dummy upstream files with deliberately invalid JSON/NPY bytes for raw-byte freeze tests."""
    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv93 = root / 'mv93'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_base'

    for d in (mv84, mv91, mv93, units.parent, vecs, model):
        d.mkdir(parents=True, exist_ok=True)

    # Deliberately write non-JSON / non-NPY bytes to prove Step-1 freeze NEVER parses or np.loads them!
    for name in m98.MV84_FILES:
        (mv84 / name).write_bytes(f'RAW-MV84-{name}-NOT-JSON'.encode('utf-8'))
    (mv91 / 'results.json').write_bytes(b'RAW-MV91-NOT-JSON')
    (mv93 / 'results.json').write_bytes(b'RAW-MV93-NOT-JSON')
    units.write_bytes(b'RAW-UNITS-NOT-JSONL')
    (vecs / 'vectors-sentence.npy').write_bytes(b'RAW-NPY-NOT-A-VALID-ARRAY')
    (vecs / 'vectors-sentence.json').write_bytes(b'RAW-VECS-META-NOT-JSON')
    for name in m98.MODERNBERT_FILES:
        (model / name).write_bytes(f'RAW-MODERNBERT-{name}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv93_results_path': mv93 / 'results.json',
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
    }


def _make_synthetic_sections(n_docs: int = 10, n_folds: int = 5) -> tuple[list[dict], list[str], dict[str, int]]:
    """Build synthetic 5-fold sections with 8 substantive roles and real-schema-matching fields."""
    rng = np.random.default_rng(9801)
    all_docs = [f'doc_{i:02d}' for i in range(n_docs)]
    fold_of_doc = {d: i % n_folds for i, d in enumerate(all_docs)}

    sections: list[dict] = []
    for d_i, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        for s_i in range(3):
            sec_name = f'sec_{s_i}'
            # Mix of shorter (< 8 substantive sents) and longer (>= 8 substantive sents) sections
            n_sents = 9 if s_i != 0 else 5
            # Choose 3..5 distinct substantive roles in 0..7
            n_roles = 3 + ((d_i + s_i) % 3)
            roles_chosen = sorted(rng.choice(8, size=n_roles, replace=False).tolist())
            para0: list[str] = []
            para1: list[str] = []
            sent_roles: dict[tuple[int, int], int] = {}
            recs: list[dict] = []
            for k in range(n_sents):
                r_idx = roles_chosen[k % n_roles]
                p_idx = 0 if k < (n_sents // 2) else 1
                in_p = len(para0) if p_idx == 0 else len(para1)
                txt = f'Synthetic doc {d_i} section {s_i} role {r_idx} sentence {k}.'
                if p_idx == 0:
                    para0.append(txt)
                else:
                    para1.append(txt)
                sent_roles[(p_idx, in_p)] = r_idx
                p8 = np.full(8, 0.02, dtype=np.float64)
                p8[r_idx] = 0.86
                vec = np.zeros(8, dtype=np.float64)
                vec[r_idx] = 1.0
                vec = vec + rng.normal(0.0, 0.15, size=8)
                vec = vec / max(1e-9, float(np.linalg.norm(vec)))
                recs.append({
                    'doc': doc,
                    'section': sec_name,
                    'para_idx': p_idx,
                    'in_para_idx': in_p,
                    'sent_idx': k,
                    'fold': fold,
                    'bge_vec': vec,
                    'role_p8': p8,
                    'mv84_role_idx': r_idx,
                    'hard_role_idx': r_idx,
                })
            # Also add one non-substantive ('other', idx=8) sentence that must never be deleted
            para1.append(f'Synthetic doc {d_i} section {s_i} context transition sentence.')
            sent_roles[(1, len(para1) - 1)] = 8
            sections.append({
                'doc': doc,
                'section': sec_name,
                'fold': fold,
                'paragraphs': [para0, para1],
                'sent_roles': sent_roles,
                'recs': recs,
                'm_set': set(roles_chosen),
            })
    return sections, all_docs, fold_of_doc


def _make_verdict_inputs(
    *,
    tr_p50: float = 0.40,
    tr_r50: float = 0.50,
    tr_ff50: float = 3.0,
    hy_p50: float = 0.40,
    hy_r50: float = 0.50,
    hy_ff50: float = 3.0,
    tr_vs_base_pr: tuple[float, float] = (0.05, 0.15),
    hy_vs_base_pr: tuple[float, float] = (0.05, 0.15),
    tr_vs_hyb_pr: tuple[float, float] = (-0.05, 0.05),
    tr_vs_hyb_r1: tuple[float, float] = (-0.05, 0.05),
    hy_vs_hyb_pr: tuple[float, float] = (-0.05, 0.05),
    hy_vs_hyb_r1: tuple[float, float] = (-0.05, 0.05),
    hy_vs_tr_pr: tuple[float, float] = (-0.05, 0.05),
    median_ms: object = 25.0,
) -> tuple[dict, dict, dict]:
    def _arm(p50: float, r50: float, ff50: float) -> dict:
        return {
            'precision_at_r50': {'figure': p50},
            'recall_at_r50': {'figure': r50},
            'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
        }

    def _diff(pr_ci: tuple[float, float], r1_ci: tuple[float, float] = (-0.05, 0.05)) -> dict:
        return {
            'delta_pr_auc': {'figure': 0.5 * (pr_ci[0] + pr_ci[1]), 'ci_lo': pr_ci[0], 'ci_hi': pr_ci[1]},
            'delta_recall_at_1ff': {'figure': 0.5 * (r1_ci[0] + r1_ci[1]), 'ci_lo': r1_ci[0], 'ci_hi': r1_ci[1]},
        }

    arms = {
        'trained_modernbert_base': _arm(tr_p50, tr_r50, tr_ff50),
        'hybrid_trained_cooc_oof': _arm(hy_p50, hy_r50, hy_ff50),
    }
    paired_diffs = {
        'trained_modernbert_base_minus_length_base_rate': _diff(tr_vs_base_pr),
        'hybrid_trained_cooc_oof_minus_length_base_rate': _diff(hy_vs_base_pr),
        'trained_modernbert_base_minus_hybrid_oof': _diff(tr_vs_hyb_pr, tr_vs_hyb_r1),
        'hybrid_trained_cooc_oof_minus_hybrid_oof': _diff(hy_vs_hyb_pr, hy_vs_hyb_r1),
        'hybrid_trained_cooc_oof_minus_trained_modernbert_base': _diff(hy_vs_tr_pr),
    }
    latency = {'median_ms_per_section': median_ms}
    return arms, paired_diffs, latency


class TestTrainedMissingMoveDetector(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_forbids_np_load_and_json_parse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'out'
            rec = root / 'prereg.json'

            with (
                mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')),
                mock.patch.object(
                    m98,
                    '_load_local_modernbert',
                    side_effect=AssertionError('model weight load forbidden in Step 1'),
                ),
            ):
                frz = m98.freeze(**paths, out=out, record_path=rec, expected_sha256=None)
                self.assertFalse(frz['step2_run'])
                self.assertEqual(frz['gpu_fits_run'], 0)
                self.assertFalse(frz['model_weights_loaded'])
                self.assertFalse(frz['np_load_called'])
                self.assertFalse(frz['upstream_contents_read'])
                self.assertFalse(frz['mv91_results_parsed'])
                self.assertFalse(frz['mv93_results_parsed'])
                self.assertEqual(frz['cloud_spend_usd'], 0.0)
                self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
                self.assertEqual(
                    set(frz['upstream_sha256'].keys()),
                    {'mv84', 'mv91', 'mv93', 'v3_units', 'v3_vectors', 'modernbert_base'},
                )
                self.assertEqual(len(frz['upstream_sha256']['mv84']), 7)
                self.assertEqual(len(frz['upstream_sha256']['modernbert_base']), 5)

                self.assertEqual(
                    frz['latency_spec']['timing_scope'],
                    'gpu_forward_pass_with_h2d_copy_after_pretokenization',
                )
                ver = m98.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
                self.assertTrue(ver['ok'])
                self.assertEqual(ver['files'], ['freeze.json'])

    def test_verify_freeze_detects_tamper_extra_file_and_missing_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'out'
            rec = root / 'prereg.json'

            m98.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            # 1. Extra file in out dir must be refused
            extra = out / 'results.json'
            extra.write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m98.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            extra.unlink()

            # 2. Tampering an upstream file must be refused
            orig = paths['mv93_results_path'].read_bytes()
            paths['mv93_results_path'].write_bytes(b'TAMPERED-MV93')
            with self.assertRaises(SystemExit):
                m98.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            paths['mv93_results_path'].write_bytes(orig)

            # 3. Tampering preregistration record must be refused
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['cloud_spend_usd'] = 1.0
            _write_json(rec, rec_obj)
            with self.assertRaises(SystemExit):
                m98.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # 4. Missing local ModernBERT-base directory must fail closed
            missing_paths = {**paths, 'model_dir': root / 'does_not_exist'}
            with self.assertRaises(SystemExit):
                m98.verify_inputs(**missing_paths, expected_sha256=None)

    def test_zero_doc_leakage_assertion_enforced(self) -> None:
        m98.assert_zero_doc_leakage(['d1', 'd2'], ['d3'])
        with self.assertRaises(SystemExit):
            m98.assert_zero_doc_leakage(['d1', 'd2'], ['d2', 'd3'])
        with self.assertRaises(SystemExit):
            m98.assert_zero_doc_leakage([], ['d3'])
        with self.assertRaises(SystemExit):
            m98.assert_zero_doc_leakage(['d1'], [])

    def test_render_section_prose_skips_unannotated_context_and_retains_other(self) -> None:
        paragraphs = [
            [
                'Unannotated heading or context sentence zero.',
                'Role zero opening sentence.',
                'Other eval sentence in paragraph zero.',
            ],
            [
                'Role one second paragraph sentence.',
                'Another unannotated sentence absent from sent_roles.',
                'Role zero second paragraph sentence.',
            ],
        ]
        sent_roles = {
            (0, 1): 0,
            (0, 2): 8,  # 'other' eval sentence present in sent_roles
            (1, 0): 1,
            (1, 2): 0,
        }

        unperturbed = m98.render_section_prose(paragraphs, sent_roles, delete_role=None)
        self.assertEqual(
            unperturbed,
            'Role zero opening sentence. Other eval sentence in paragraph zero.\n\n'
            'Role one second paragraph sentence. Role zero second paragraph sentence.',
        )
        self.assertNotIn('Unannotated heading', unperturbed)
        self.assertNotIn('Another unannotated', unperturbed)
        self.assertIn('Other eval sentence in paragraph zero.', unperturbed)

        deleted_r0 = m98.render_section_prose(paragraphs, sent_roles, delete_role=0)
        self.assertEqual(
            deleted_r0,
            'Other eval sentence in paragraph zero.\n\nRole one second paragraph sentence.',
        )
        self.assertNotIn('Unannotated heading', deleted_r0)
        self.assertNotIn('Another unannotated', deleted_r0)
        self.assertNotIn('Role zero', deleted_r0)
        self.assertIn('Other eval sentence in paragraph zero.', deleted_r0)

    def test_tokenize_section_prose_exact_max_length_not_counted_as_truncated(self) -> None:
        def _fake_tok(text: str, *, truncation: bool = True, max_length: int = 8, **kwargs):
            toks = list(range(1, len(text.split()) + 1))
            ids = [101] + toks + [102]
            if truncation and len(ids) > max_length:
                ids = ids[: max_length - 1] + [102]
            return {
                'input_ids': ids,
                'attention_mask': [1] * len(ids),
                'special_tokens_mask': [1] + [0] * (len(ids) - 2) + [1],
            }

        # Exact max_length=6 (4 words + CLS + SEP = 6) -> NOT truncated
        ids_eq, _, _, tr_eq = m98._tokenize_section_prose(_fake_tok, 'a b c d', max_length=6)
        self.assertEqual(len(ids_eq), 6)
        self.assertFalse(tr_eq)

        # Longer than max_length=6 (5 words + CLS + SEP = 7 > 6) -> truncated
        ids_gt, _, _, tr_gt = m98._tokenize_section_prose(_fake_tok, 'a b c d e', max_length=6)
        self.assertEqual(len(ids_gt), 6)
        self.assertTrue(tr_gt)

    def test_synthetic_deletion_views_and_absent_role_loss_mask_invariants(self) -> None:
        sections, _, _ = _make_synthetic_sections(n_docs=10, n_folds=5)
        for fold in range(5):
            views = m98.generate_synthetic_deletion_views(
                sections, held_out_fold=fold, epoch=0, seed=m98.TRAIN_SEED + fold,
            )
            self.assertGreater(len(views), 0)
            val_docs = {s['doc'] for s in sections if s['fold'] == fold}
            for v in views:
                self.assertNotIn(v['doc'], val_docs)
                self.assertNotEqual(v['fold'], fold)
                self.assertTrue(v['text'].strip())
                targets = v['targets']
                mask = v['loss_mask']
                m_set = v['m_set']
                self.assertEqual(len(targets), m98.SUBSTANTIVE_ROLES)
                self.assertEqual(len(mask), m98.SUBSTANTIVE_ROLES)
                if v['deleted_role'] is None:
                    # Unperturbed view: all targets 0; mask True iff role not in m_set
                    self.assertTrue(all(t == 0.0 for t in targets))
                    for r in range(m98.SUBSTANTIVE_ROLES):
                        self.assertEqual(mask[r], r not in m_set)
                else:
                    del_r = int(v['deleted_role'])
                    self.assertIn(del_r, m_set)
                    # Deleted role sentences must be absent from rendered text
                    self.assertNotIn(f'role {del_r} sentence', v['text'])
                    # Non-substantive 'other' sentence must remain in rendered text
                    self.assertIn('context transition sentence.', v['text'])
                    for r in range(m98.SUBSTANTIVE_ROLES):
                        if r == del_r:
                            self.assertEqual(targets[r], 1.0)
                            self.assertTrue(mask[r])
                        elif r not in m_set:
                            self.assertEqual(targets[r], 0.0)
                            self.assertTrue(mask[r])
                        else:
                            # Present roles MUST be masked out of the loss
                            self.assertEqual(targets[r], 0.0)
                            self.assertFalse(mask[r])

        # Determinism check for identical (fold, epoch, seed)
        v1 = m98.generate_synthetic_deletion_views(sections, held_out_fold=0, epoch=1, seed=m98.TRAIN_SEED)
        v2 = m98.generate_synthetic_deletion_views(sections, held_out_fold=0, epoch=1, seed=m98.TRAIN_SEED)
        self.assertEqual(v1, v2)

    def test_non_pad_non_special_mean_pooling_including_truncated_sequence(self) -> None:
        # Tokens: [CLS]=0 (special), tok1=1, tok2=2, [SEP]=3 (special), [PAD]=4 (pad)
        hidden = np.array([
            [100.0, -100.0],  # CLS (excluded)
            [2.0, 4.0],       # valid
            [6.0, 8.0],       # valid
            [999.0, 999.0],   # SEP (excluded)
            [-500.0, 500.0],  # PAD (excluded)
        ], dtype=np.float64)
        attn = np.array([1, 1, 1, 1, 0], dtype=np.int64)
        special = np.array([1, 0, 0, 1, 1], dtype=np.int64)
        pooled = m98.pool_valid_tokens_numpy(hidden, attn, special)
        np.testing.assert_allclose(pooled, np.array([4.0, 6.0]), atol=1e-12)

        # Truncated sequence with trailing SEP at max_length boundary (no pad, only CLS & SEP special)
        hidden_trunc = np.array([
            [50.0, 50.0],    # CLS (excluded)
            [1.0, 3.0],      # valid
            [3.0, 5.0],      # valid
            [5.0, 7.0],      # valid
            [-99.0, -99.0],  # truncated boundary SEP (excluded)
        ], dtype=np.float64)
        attn_trunc = np.array([1, 1, 1, 1, 1], dtype=np.int64)
        special_trunc = np.array([1, 0, 0, 0, 1], dtype=np.int64)
        pooled_trunc = m98.pool_valid_tokens_numpy(hidden_trunc, attn_trunc, special_trunc)
        np.testing.assert_allclose(pooled_trunc, np.array([3.0, 5.0]), atol=1e-12)

        # All-masked/empty must raise ValueError (fail-closed)
        with self.assertRaises(ValueError):
            m98.pool_valid_tokens_numpy(
                hidden[:2],
                np.array([0, 0], dtype=np.int64),
                np.array([1, 1], dtype=np.int64),
            )

    def test_pure_inference_latency_vram_guard_resets_peak_stats_after_cleanup(self) -> None:
        events: list[str] = []

        def _fake_cleanup() -> None:
            events.append('cleanup')

        def _fake_reset_peak() -> None:
            events.append('reset_peak')

        def _fake_sync() -> None:
            events.append('sync')

        def _fake_forward(item: int) -> None:
            events.append(f'fwd_{item}')

        res = m98.measure_pure_inference_latency(
            items=[0, 1, 2],
            forward_fn=_fake_forward,
            warmup_count=1,
            cleanup_fn=_fake_cleanup,
            reset_peak_fn=_fake_reset_peak,
            sync_fn=_fake_sync,
            peak_vram_mb_fn=lambda: 612.5,
        )
        # Cleanup and peak-memory reset MUST occur strictly before any warmup/timed forward pass
        self.assertEqual(events[:3], ['cleanup', 'reset_peak', 'fwd_0'])
        self.assertEqual(res['n_warmup'], 1)
        self.assertEqual(res['n_sections'], 3)
        self.assertEqual(res['peak_vram_mb'], 612.5)
        self.assertGreater(res['median_ms_per_section'], 0.0)
        self.assertTrue(math.isfinite(res['p95_ms_per_section']))
        self.assertTrue(0.0 <= res['share_sections_under_100ms'] <= 1.0)

    def test_oof_hybrid_logistic_and_end_to_end_evaluate_with_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'out'
            rec = root / 'prereg.json'
            sections, all_docs, fold_of_doc = _make_synthetic_sections(n_docs=10, n_folds=5)
            role_names = [f'role_{i}' for i in range(m98.SUBSTANTIVE_ROLES)]

            # Compute exact Part B base scores on synthetic sections so we can synthesize mv91 & mv93 parity refs
            part_b_data = m98._compute_part_b_base_scores(
                sections, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5,
            )
            y_arr = part_b_data['y']
            folds_arr = part_b_data['folds']
            docs_list = part_b_data['docs']
            orig_len = part_b_data['orig_len']
            ge8_mask = orig_len >= 8
            ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]

            from experiments import d112_5x_g05_operational_rescue as rescue
            mv91_arms = {
                arm: rescue.evaluate_oof_operational_metrics_safe(
                    part_b_data['raw_scores'][arm], y_arr, docs_list, folds_arr,
                    all_docs=all_docs, fold_of_doc=fold_of_doc,
                    n_folds=5, bootstrap_draws=20, bootstrap_seed=m98.BOOT_SEED,
                )
                for arm in m98.PART_B_BASE_ARMS
            }
            mv93_ge8 = {
                arm: rescue.evaluate_oof_operational_metrics_safe(
                    part_b_data['raw_scores'][arm][ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
                    all_docs=all_docs, fold_of_doc=fold_of_doc,
                    n_folds=5, bootstrap_draws=20, bootstrap_seed=m98.BOOT_SEED,
                )
                for arm in m98.MV93_GE8_PARITY_ARMS
            }
            _write_json(paths['mv91_results_path'], {'part_b_missing_move': {'raw_prob': {'arms': mv91_arms}}})
            _write_json(
                paths['mv93_results_path'],
                {
                    'part_b_missing_move_rescue': {
                        'base_raw_prob': {'arms': mv91_arms},
                        'policies': {arm: {'len_gated_ge8': mv93_ge8[arm]} for arm in m98.MV93_GE8_PARITY_ARMS},
                    },
                },
            )

            # Freeze (blind) after writing synthetic mv91/mv93 files
            m98.freeze(**paths, out=out, record_path=rec, expected_sha256=None)
            ver = m98.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # Synthesize Step 2 outputs (oof_predictions.npz, fit_summary.json, latency.json)
            rng = np.random.default_rng(777)
            logits = np.where(y_arr == 1, rng.normal(2.2, 0.5, size=len(y_arr)), rng.normal(-2.0, 0.5, size=len(y_arr)))
            probs = 1.0 / (1.0 + np.exp(-logits))
            np.savez(
                out / 'oof_predictions.npz',
                item_ids=np.asarray(part_b_data['item_ids']),
                logits=logits,
                probs=probs,
                y=y_arr,
                folds=folds_arr,
                roles=part_b_data['roles'],
                orig_len=orig_len,
                doc_ids=np.asarray(docs_list),
                sec_ids=np.asarray(part_b_data['sections']),
            )
            _write_json(out / 'fit_summary.json', {
                'row': m98.ROW,
                'gate': m98.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'zero_doc_leakage_verified': True,
            })
            _write_json(out / 'latency.json', {
                'row': m98.ROW,
                'gate': m98.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'median_ms_per_section': 18.5,
                'p95_ms_per_section': 29.0,
                'mean_ms_per_section': 19.2,
                'share_sections_under_100ms': 1.0,
                'peak_vram_mb': 640.0,
            })

            with mock.patch.object(
                m98,
                '_load_mv84_sections_for_part_b',
                return_value=(sections, role_names, all_docs, fold_of_doc),
            ):
                res = m98.evaluate(
                    out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=20,
                )
            self.assertTrue(res['parity_check']['ok'])
            self.assertLessEqual(res['parity_check']['max_abs_diff'], m98.PARITY_ATOL)
            self.assertEqual(set(res['full_denominator']['arms'].keys()), set(m98.ALL_EVAL_ARMS))
            self.assertEqual(set(res['len_gated_ge8']['arms'].keys()), set(m98.ALL_EVAL_ARMS))
            self.assertEqual(len(res['per_role_breakdown']['trained_modernbert_base']), m98.SUBSTANTIVE_ROLES)
            self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_per_section')

            # Parity failure must fail closed
            bad_mv91 = json.loads(paths['mv91_results_path'].read_text(encoding='utf-8'))
            bad_mv91['part_b_missing_move']['raw_prob']['arms']['hybrid_oof']['pr_auc']['figure'] += 0.05
            _write_json(paths['mv91_results_path'], bad_mv91)
            with (
                mock.patch.object(
                    m98,
                    '_load_mv84_sections_for_part_b',
                    return_value=(sections, role_names, all_docs, fold_of_doc),
                ),
                self.assertRaises(SystemExit),
            ):
                m98._verify_parity(
                    res['full_denominator']['arms'],
                    res['len_gated_ge8']['arms'],
                    paths['mv91_results_path'],
                    paths['mv93_results_path'],
                )

    def test_evaluate_verdicts_all_exhaustive_branches_and_fail_closed_latency(self) -> None:
        # 1a. rescues_missing_move_to_g05_bar (trained clears G-05 bar AND beats length_base_rate)
        v = m98.evaluate_verdicts(*_make_verdict_inputs(
            tr_p50=0.75, tr_r50=0.55, tr_ff50=0.8, tr_vs_base_pr=(0.05, 0.20),
            hy_vs_hyb_pr=(0.05, 0.20), hy_vs_tr_pr=(0.01, 0.08), median_ms=42.0,
        ))
        self.assertEqual(v['trained_missing_move_g05_verdict'], 'rescues_missing_move_to_g05_bar')
        self.assertEqual(v['hybrid_cooc_gain_verdict'], 'hybrid_beats_both_components')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 1b. Clears p50/r50/ff50 but fails to beat length_base_rate -> NOT rescued
        v_nobase = m98.evaluate_verdicts(*_make_verdict_inputs(
            tr_p50=0.75, tr_r50=0.55, tr_ff50=0.8, tr_vs_base_pr=(-0.01, 0.10),
            hy_vs_base_pr=(-0.01, 0.10), median_ms=100.0,
        ))
        self.assertEqual(v_nobase['trained_missing_move_g05_verdict'], 'fails_to_beat_hybrid_oof')
        self.assertEqual(v_nobase['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 2a. beats_hybrid_oof_below_g05_bar (via delta_pr_auc without hurting recall_at_1ff) + trained_alone_sufficient
        v2 = m98.evaluate_verdicts(*_make_verdict_inputs(
            tr_vs_hyb_pr=(0.02, 0.12), tr_vs_hyb_r1=(-0.01, 0.04),
            hy_vs_tr_pr=(-0.02, 0.02), median_ms=125.0,
        ))
        self.assertEqual(v2['trained_missing_move_g05_verdict'], 'beats_hybrid_oof_below_g05_bar')
        self.assertEqual(v2['hybrid_cooc_gain_verdict'], 'trained_alone_sufficient')
        self.assertEqual(v2['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 2b. beats delta_pr_auc but HURTS recall_at_1ff (ci_hi < 0) -> fails_to_beat_hybrid_oof
        v_hurt = m98.evaluate_verdicts(*_make_verdict_inputs(
            tr_vs_hyb_pr=(0.02, 0.12), tr_vs_hyb_r1=(-0.10, -0.01),
            hy_vs_hyb_pr=(-0.05, 0.01), hy_vs_hyb_r1=(-0.05, 0.01),
        ))
        self.assertEqual(v_hurt['trained_missing_move_g05_verdict'], 'fails_to_beat_hybrid_oof')

        # 2c. beats via delta_recall_at_1ff without hurting pr_auc -> beats_hybrid_oof_below_g05_bar
        v_r1 = m98.evaluate_verdicts(*_make_verdict_inputs(
            hy_vs_hyb_pr=(-0.01, 0.03), hy_vs_hyb_r1=(0.03, 0.12),
        ))
        self.assertEqual(v_r1['trained_missing_move_g05_verdict'], 'beats_hybrid_oof_below_g05_bar')
        self.assertEqual(v_r1['hybrid_cooc_gain_verdict'], 'cooc_dominates_or_mixed')

        # 3. Fail-closed latency checks: None, NaN, inf, -1.0, 0.0, bool, string -> ValueError
        for bad_ms in (None, float('nan'), float('inf'), float('-inf'), -5.0, 0.0, True, '50.0'):
            with self.assertRaises(ValueError):
                m98.evaluate_verdicts(*_make_verdict_inputs(median_ms=bad_ms))


if __name__ == '__main__':
    unittest.main()
