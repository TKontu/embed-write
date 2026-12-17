"""Tests for MV-101: D-112 Move-Initialized ModernBERT-large (MV-84 395M) Section-Level Missing-Move Detector."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mv84_init_missing_move_detector as m101


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _make_synthetic_upstream_files(root: Path) -> dict[str, Path]:
    """Create minimal dummy upstream files with deliberately invalid JSON/NPY/safetensors bytes for Step-1 freeze."""
    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv93 = root / 'mv93'
    mv98 = root / 'mv98'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_large'

    for d in (mv84, mv91, mv93, mv98, units.parent, vecs, model):
        d.mkdir(parents=True, exist_ok=True)

    # Deliberately write non-JSON / non-NPY / non-safetensors bytes to prove Step-1 freeze NEVER parses them!
    for rel in m101.MV84_FILES:
        p = mv84 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'RAW-MV84-{rel}-NOT-JSON'.encode('utf-8'))
    (mv91 / 'results.json').write_bytes(b'RAW-MV91-NOT-JSON')
    (mv93 / 'results.json').write_bytes(b'RAW-MV93-NOT-JSON')
    for name in m101.MV98_FILES:
        (mv98 / name).write_bytes(f'RAW-MV98-{name}-NOT-JSON'.encode('utf-8'))
    units.write_bytes(b'RAW-UNITS-NOT-JSONL')
    (vecs / 'vectors-sentence.npy').write_bytes(b'RAW-NPY-NOT-A-VALID-ARRAY')
    (vecs / 'vectors-sentence.json').write_bytes(b'RAW-VECS-META-NOT-JSON')
    for name in m101.MODERNBERT_LARGE_FILES:
        (model / name).write_bytes(f'RAW-MODERNBERT-LARGE-{name}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv93_results_path': mv93 / 'results.json',
        'mv98_dir': mv98,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
    }


def _make_synthetic_sections(n_docs: int = 10, n_folds: int = 5) -> tuple[list[dict], list[str], dict[str, int]]:
    """Build synthetic 5-fold sections with 8 substantive roles and real-schema-matching fields."""
    rng = np.random.default_rng(10101)
    all_docs = [f'doc_{i:02d}' for i in range(n_docs)]
    fold_of_doc = {d: i % n_folds for i, d in enumerate(all_docs)}

    sections: list[dict] = []
    for d_i, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        for s_i in range(3):
            sec_name = f'sec_{s_i}'
            n_sents = 9 if s_i != 0 else 5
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
                txt = f'Synthetic doc {d_i} section {s_i} ROLE_TOKEN_{r_idx} sentence {k}.'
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
            # Non-substantive 'other' sentence (role 8) must never be deleted
            para1.append(f'Synthetic doc {d_i} section {s_i} OTHER_TRANSITION sentence.')
            sent_roles[(1, len(para1) - 1)] = 8
            # Unannotated context sentence (not in sent_roles) must be skipped
            para0.append(f'Synthetic doc {d_i} section {s_i} UNANNOTATED_CONTEXT sentence.')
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
    arm_metrics: dict[str, tuple[float, float, float]] | None = None,
    diff_overrides: dict[str, tuple[tuple[float, float], tuple[float, float]]] | None = None,
    median_ms: object = 35.0,
) -> tuple[dict, dict, dict]:
    def _arm(p50: float, r50: float, ff50: float) -> dict:
        return {
            'precision_at_r50': {'figure': p50},
            'recall_at_r50': {'figure': r50},
            'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
        }

    def _diff(pr_ci: tuple[float, float], r1_ci: tuple[float, float]) -> dict:
        return {
            'delta_pr_auc': {'figure': 0.5 * (pr_ci[0] + pr_ci[1]), 'ci_lo': pr_ci[0], 'ci_hi': pr_ci[1]},
            'delta_recall_at_1ff': {'figure': 0.5 * (r1_ci[0] + r1_ci[1]), 'ci_lo': r1_ci[0], 'ci_hi': r1_ci[1]},
        }

    mv101_arms = (
        'mv84_init_missing_large',
        'mv84_init_missing_large_cal_oof',
        'hybrid_mv84_large_cooc_oof',
        'hybrid_mv84_large_mv98_cooc_oof',
    )
    baselines = (
        'length_base_rate',
        'hybrid_oof',
        'mv98_trained_modernbert_base',
        'mv98_hybrid_trained_cooc_oof',
    )
    arms = {a: _arm(0.55, 0.50, 2.5) for a in mv101_arms}
    if arm_metrics:
        for a, (p50, r50, ff50) in arm_metrics.items():
            arms[a] = _arm(p50, r50, ff50)

    paired_diffs: dict[str, dict] = {}
    for a in mv101_arms:
        for b in baselines:
            paired_diffs[f'{a}_minus_{b}'] = _diff((-0.05, 0.05), (-0.05, 0.05))
    if diff_overrides:
        for k, (pr_ci, r1_ci) in diff_overrides.items():
            paired_diffs[k] = _diff(pr_ci, r1_ci)

    latency = {'median_ms_per_section': median_ms}
    return arms, paired_diffs, latency


class TestMv84InitMissingMoveDetector(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_forbids_np_load_and_weight_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv101-out'
            rec = root / 'prereg.json'

            with (
                mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')),
                mock.patch.object(
                    m101,
                    '_load_mv84_init_modernbert_large',
                    side_effect=AssertionError('model weight load forbidden in Step 1'),
                ),
            ):
                frz = m101.freeze(**paths, out=out, record_path=rec, expected_sha256=None)
                self.assertFalse(frz['step2_run'])
                self.assertEqual(frz['gpu_fits_run'], 0)
                self.assertFalse(frz['model_weights_loaded'])
                self.assertFalse(frz['np_load_called'])
                self.assertFalse(frz['upstream_contents_read'])
                self.assertFalse(frz['mv91_results_parsed'])
                self.assertFalse(frz['mv93_results_parsed'])
                self.assertFalse(frz['mv98_results_parsed'])
                self.assertEqual(frz['cloud_spend_usd'], 0.0)
                self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
                self.assertEqual(
                    set(frz['upstream_sha256'].keys()),
                    {'mv84', 'mv91', 'mv93', 'mv98', 'v3_units', 'v3_vectors', 'modernbert_large'},
                )
                self.assertEqual(len(frz['upstream_sha256']['mv84']), 17)
                self.assertEqual(len(frz['upstream_sha256']['mv98']), 2)
                self.assertEqual(len(frz['upstream_sha256']['modernbert_large']), 5)
                self.assertEqual(frz['model_spec']['max_length'], 4096)
                self.assertEqual(frz['model_spec']['hidden_size'], 1024)
                self.assertEqual(frz['training_spec']['pos_weight'], 1.0)
                self.assertTrue(frz['training_spec']['gradient_checkpointing_train'])
                self.assertEqual(frz['seeds']['train_fold_0'], 101000)
                self.assertEqual(frz['seeds']['train_fold_4'], 101004)
                self.assertEqual(frz['seeds']['boot'], 101100)

                ver = m101.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
                self.assertTrue(ver['ok'])
                self.assertEqual(ver['files'], ['freeze.json'])

    def test_verify_freeze_refuses_tamper_extra_file_and_missing_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv101-out'
            rec = root / 'prereg.json'

            m101.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            # 1. Extra file in out dir must be refused
            extra = out / 'results.json'
            extra.write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m101.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            extra.unlink()

            # 2. Tampering an upstream file must be refused
            mv98_res = paths['mv98_dir'] / 'results.json'
            orig = mv98_res.read_bytes()
            mv98_res.write_bytes(b'TAMPERED-MV98')
            with self.assertRaises(SystemExit):
                m101.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            mv98_res.write_bytes(orig)

            # 3. Tampering preregistration record must be refused
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['cloud_spend_usd'] = 1.0
            _write_json(rec, rec_obj)
            with self.assertRaises(SystemExit):
                m101.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # 4. Missing local ModernBERT-large directory must fail closed
            missing_paths = {**paths, 'model_dir': root / 'does_not_exist'}
            with self.assertRaises(SystemExit):
                m101.verify_inputs(**missing_paths, expected_sha256=None)

    def test_mv84_fold_match_24_doc_with_zero_eligible_doc_and_negative_refusals(self) -> None:
        # 24 docs across 5 folds; doc_23 has 0 eligible sections so active eligible docs = 23
        mv84_map = {f'doc_{i:02d}': i % 5 for i in range(24)}
        full_map = dict(mv84_map)
        active_docs = [f'doc_{i:02d}' for i in range(23)]  # doc_23 (fold 3) has 0 eligible sections

        for k in range(5):
            train_docs = [d for d in active_docs if full_map[d] != k]
            val_docs = [d for d in active_docs if full_map[d] == k]
            ckpt_meta = {
                'fold': k,
                'arm': 'shared',
                'seed': 84001,
                'plan_sha256': 'plan_abc',
                'weights_sha256': f'weights_{k}',
            }
            m101.assert_mv84_fold_match(
                fold=k,
                train_docs=train_docs,
                val_docs=val_docs,
                mv84_fold_of_doc=mv84_map,
                ckpt_meta=ckpt_meta,
                fold_of_doc=full_map,
                expected_plan_sha256='plan_abc',
                expected_weights_sha256=f'weights_{k}',
            )

        # Cross-fold leakage: putting a fold-0 val doc into train_docs must fail
        f0_tr = [d for d in active_docs if full_map[d] != 0]
        f0_va = [d for d in active_docs if full_map[d] == 0]
        with self.assertRaises(SystemExit):
            m101.assert_mv84_fold_match(0, f0_tr + [f0_va[0]], f0_va, mv84_map, fold_of_doc=full_map)

        # Full fold map mismatch must fail
        bad_map = dict(full_map)
        bad_map['doc_23'] = 0
        with self.assertRaises(SystemExit):
            m101.assert_mv84_fold_match(0, f0_tr, f0_va, mv84_map, fold_of_doc=bad_map)

        # Checkpoint metadata mismatches (fold, arm, seed, plan_sha256, weights_sha256) must fail
        base_meta = {'fold': 0, 'arm': 'shared', 'seed': 84001, 'plan_sha256': 'p', 'weights_sha256': 'w'}
        for bad_patch in (
            {'fold': 1},
            {'arm': 'role_only'},
            {'seed': 84002},
            {'plan_sha256': 'wrong'},
            {'weights_sha256': 'wrong'},
        ):
            with self.assertRaises(SystemExit):
                m101.assert_mv84_fold_match(
                    0, f0_tr, f0_va, mv84_map, ckpt_meta={**base_meta, **bad_patch},
                    fold_of_doc=full_map, expected_plan_sha256='p', expected_weights_sha256='w',
                )

    def test_extract_mv84_encoder_state_dict_ignores_20_heads_and_fails_closed(self) -> None:
        enc_keys = [f'layers.{i}.weight' for i in range(170)]
        head_keys = [f'heads.task_{j}.weight' for j in range(20)]
        sd = {f'encoder.{k}': k for k in enc_keys}
        for hk in head_keys:
            sd[hk] = hk

        enc_state, ignored = m101.extract_mv84_encoder_state_dict(sd, enc_keys)
        self.assertEqual(len(enc_state), 170)
        self.assertEqual(len(ignored), 20)
        self.assertEqual(set(enc_state.keys()), set(enc_keys))

        # Missing encoder key -> refuse
        sd_missing = dict(sd)
        del sd_missing['encoder.layers.0.weight']
        with self.assertRaises(SystemExit):
            m101.extract_mv84_encoder_state_dict(sd_missing, enc_keys)

        # Unexpected encoder key -> refuse
        sd_extra_enc = dict(sd)
        sd_extra_enc['encoder.layers.999.weight'] = 'extra'
        with self.assertRaises(SystemExit):
            m101.extract_mv84_encoder_state_dict(sd_extra_enc, enc_keys)

        # Unknown non-encoder/non-head key -> refuse
        sd_unknown = dict(sd)
        sd_unknown['stray_param'] = 'bad'
        with self.assertRaises(SystemExit):
            m101.extract_mv84_encoder_state_dict(sd_unknown, enc_keys)

    def test_synthetic_deletion_views_zero_leaked_role_sentences_and_unannotated_skip(self) -> None:
        sections, _, _ = _make_synthetic_sections(n_docs=10, n_folds=5)
        for fold in range(5):
            views = m101.generate_synthetic_deletion_views(
                sections, held_out_fold=fold, epoch=0, seed=m101.TRAIN_SEED + fold,
            )
            self.assertGreater(len(views), 0)
            for v in views:
                self.assertNotEqual(v['fold'], fold)
                self.assertNotIn('UNANNOTATED_CONTEXT', v['text'])
                self.assertIn('OTHER_TRANSITION', v['text'])
                m_set = set(v['m_set'])
                del_r = v['deleted_role']
                if del_r is not None:
                    self.assertNotIn(f'ROLE_TOKEN_{del_r} ', v['text'])
                    for r in range(8):
                        if r == del_r:
                            self.assertEqual(v['targets'][r], 1.0)
                            self.assertTrue(v['loss_mask'][r])
                        elif r not in m_set:
                            self.assertEqual(v['targets'][r], 0.0)
                            self.assertTrue(v['loss_mask'][r])
                        else:
                            self.assertFalse(v['loss_mask'][r])
                else:
                    for r in range(8):
                        self.assertEqual(v['targets'][r], 0.0)
                        self.assertEqual(v['loss_mask'][r], r not in m_set)

    def test_unweighted_bce_and_per_role_platt_oof_zero_leakage(self) -> None:
        self.assertEqual(m101.POS_WEIGHT, 1.0)

        rng = np.random.default_rng(10199)
        n = 400
        folds = np.arange(n, dtype=np.int64) % 5
        roles = (np.arange(n, dtype=np.int64) // 5) % 8
        y = (rng.random(n) < (0.2 + 0.07 * roles)).astype(np.int8)
        logits = rng.normal(loc=np.where(y == 1, 1.4, -1.2), scale=0.8)

        cal_probs, cal_info = m101.fit_per_role_platt_oof(logits, y, roles, folds, n_folds=5)
        self.assertEqual(cal_probs.shape, (n,))
        self.assertTrue(np.all(np.isfinite(cal_probs)))
        self.assertTrue(np.all((cal_probs >= 0.0) & (cal_probs <= 1.0)))
        self.assertEqual(len(cal_info), 5)
        for k in range(5):
            self.assertEqual(len(cal_info[str(k)]), 8)
            for r in range(8):
                self.assertTrue(cal_info[str(k)][str(r)]['converged'])
                self.assertLessEqual(cal_info[str(k)][str(r)]['grad_norm'], m101.LOGISTIC_GTOL)

        # Zero-leakage test: perturbing fold 2's labels and logits MUST NOT change fold 2's fitted (intercept, slope)
        logits_pert = logits.copy()
        y_pert = y.copy()
        f2_mask = folds == 2
        logits_pert[f2_mask] = -9.0
        y_pert[f2_mask] = 1 - y_pert[f2_mask]
        _, cal_info_pert = m101.fit_per_role_platt_oof(logits_pert, y_pert, roles, folds, n_folds=5)
        for r in range(8):
            self.assertEqual(cal_info['2'][str(r)]['intercept'], cal_info_pert['2'][str(r)]['intercept'])
            self.assertEqual(cal_info['2'][str(r)]['slope'], cal_info_pert['2'][str(r)]['slope'])

        # Role-isolation test: perturbing role 0 in all folds MUST NOT change role 1's calibrated predictions
        logits_r0 = logits.copy()
        logits_r0[roles == 0] += 5.0
        cal_probs_r0, _ = m101.fit_per_role_platt_oof(logits_r0, y, roles, folds, n_folds=5)
        np.testing.assert_allclose(cal_probs[roles == 1], cal_probs_r0[roles == 1], atol=0.0, rtol=0.0)

    def test_end_to_end_synthetic_evaluate_parity_and_fail_closed_guards(self) -> None:
        from experiments import d112_5x_g05_operational_discovery as g05
        from experiments import d112_5x_g05_operational_rescue as rescue

        sections, all_docs, fold_of_doc = _make_synthetic_sections(n_docs=10, n_folds=5)
        substantive_roles = [f'role_{i}' for i in range(8)]
        part_b = m101._compute_part_b_base_scores(sections, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5)

        rng = np.random.default_rng(10155)
        y_arr = part_b['y']
        folds_arr = part_b['folds']
        roles_arr = part_b['roles']
        orig_len_arr = part_b['orig_len']
        docs_list = part_b['docs']

        mv98_logits = rng.normal(loc=np.where(y_arr == 1, 1.3, -1.0), scale=0.8)
        mv98_probs = g05._sigmoid(mv98_logits)
        mv98_hyb_probs, _ = m101._fit_oof_logistic(
            [part_b['raw_scores']['hybrid_oof'], mv98_probs],
            y_arr, folds_arr, n_folds=5, arm_name='mv98_hybrid_trained_cooc_oof',
        )
        mv101_logits = rng.normal(loc=np.where(y_arr == 1, 2.2, -1.5), scale=0.7)
        mv101_probs = g05._sigmoid(mv101_logits)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv101-out'
            rec = root / 'prereg.json'

            # Compute exact parity reference metrics for mv91, mv93, mv98
            full_ref_scores = {
                **part_b['raw_scores'],
                'trained_modernbert_base': mv98_probs,
                'hybrid_trained_cooc_oof': mv98_hyb_probs,
            }
            full_ref_arms = {
                name: rescue.evaluate_oof_operational_metrics_safe(
                    sc, y_arr, docs_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                    n_folds=5, bootstrap_draws=40, bootstrap_seed=m101.BOOT_SEED,
                )
                for name, sc in full_ref_scores.items()
            }
            ge8_mask = orig_len_arr >= 8
            ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
            ge8_ref_arms = {
                name: rescue.evaluate_oof_operational_metrics_safe(
                    sc[ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
                    all_docs=all_docs, fold_of_doc=fold_of_doc,
                    n_folds=5, bootstrap_draws=40, bootstrap_seed=m101.BOOT_SEED,
                )
                for name, sc in full_ref_scores.items()
            }

            _write_json(paths['mv91_results_path'], {
                'part_b_missing_move': {
                    'raw_prob': {'arms': {a: full_ref_arms[a] for a in m101.PART_B_BASE_ARMS}},
                },
            })
            _write_json(paths['mv93_results_path'], {
                'part_b_missing_move_rescue': {
                    'base_raw_prob': {'arms': {a: full_ref_arms[a] for a in m101.PART_B_BASE_ARMS}},
                    'policies': {a: {'len_gated_ge8': ge8_ref_arms[a]} for a in m101.MV93_GE8_PARITY_ARMS},
                },
            })
            _write_json(paths['mv98_dir'] / 'results.json', {
                'full_denominator': {'arms': full_ref_arms},
                'len_gated_ge8': {'arms': ge8_ref_arms},
            })
            np.savez(
                paths['mv98_dir'] / 'oof_predictions.npz',
                item_ids=np.asarray(part_b['item_ids']),
                logits=mv98_logits,
                probs=mv98_probs,
                y=y_arr,
                folds=folds_arr,
                roles=roles_arr,
                orig_len=orig_len_arr,
                doc_ids=np.asarray(docs_list),
                sec_ids=np.asarray(part_b['sections']),
            )

            m101.freeze(**paths, out=out, record_path=rec, expected_sha256=None)
            ver = m101.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            np.savez(
                out / 'oof_predictions.npz',
                item_ids=np.asarray(part_b['item_ids']),
                logits=mv101_logits,
                probs=mv101_probs,
                y=y_arr,
                folds=folds_arr,
                roles=roles_arr,
                orig_len=orig_len_arr,
                doc_ids=np.asarray(docs_list),
                sec_ids=np.asarray(part_b['sections']),
            )
            fit_summary = {
                'row': m101.ROW,
                'gate': m101.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'zero_doc_leakage_verified': True,
                'mv84_fold_doc_match_verified': True,
                'n_pairs': len(y_arr),
                'n_folds': 5,
            }
            _write_json(out / 'fit_summary.json', fit_summary)
            _write_json(out / 'latency.json', {
                'row': m101.ROW,
                'gate': m101.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'median_ms_per_section': 48.2,
                'p95_ms_per_section': 84.1,
                'mean_ms_per_section': 51.0,
                'share_sections_under_100ms': 0.98,
                'peak_vram_mb': 3120.0,
            })

            with mock.patch.object(
                m101,
                '_load_mv84_sections_for_part_b',
                return_value=(sections, substantive_roles, all_docs, fold_of_doc),
            ):
                res = m101.evaluate(
                    out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40,
                )
                self.assertTrue(res['parity_check']['ok'])
                self.assertEqual(res['parity_check']['checked_fields'], 184)
                self.assertLessEqual(res['parity_check']['max_abs_diff'], m101.PARITY_ATOL)
                self.assertEqual(set(res['full_denominator']['arms'].keys()), set(m101.ALL_EVAL_ARMS))
                self.assertEqual(set(res['len_gated_ge8']['arms'].keys()), set(m101.ALL_EVAL_ARMS))
                self.assertEqual(len(res['per_role_breakdown']['mv84_init_missing_large_cal_oof']), 8)
                self.assertIn('len_gated_ge8_g05_diagnostics', res)
                self.assertIn('per_role_platt_oof_folds', res)
                self.assertIn('hybrid_mv84_large_cooc_oof_folds', res)
                self.assertIn('hybrid_mv84_large_mv98_cooc_oof_folds', res)

                # Fail-closed guard: mv84_fold_doc_match_verified = False must refuse
                _write_json(out / 'fit_summary.json', {**fit_summary, 'mv84_fold_doc_match_verified': False})
                with self.assertRaises(SystemExit):
                    m101.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)

                # Fail-closed guard: zero_doc_leakage_verified = False must refuse
                _write_json(out / 'fit_summary.json', {**fit_summary, 'zero_doc_leakage_verified': False})
                with self.assertRaises(SystemExit):
                    m101.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)
                _write_json(out / 'fit_summary.json', fit_summary)

                # Fail-closed guard: parity mismatch must refuse
                bad_mv98 = json.loads((paths['mv98_dir'] / 'results.json').read_text(encoding='utf-8'))
                bad_mv98['full_denominator']['arms']['trained_modernbert_base']['pr_auc']['figure'] += 0.05
                _write_json(paths['mv98_dir'] / 'results.json', bad_mv98)
                with self.assertRaises(SystemExit):
                    m101.evaluate(
                        out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40,
                    )

    def test_evaluate_verdicts_all_branches_and_fail_closed_latency(self) -> None:
        # 1a. rescues_missing_move_to_g05_bar
        arms, diffs, lat = _make_verdict_inputs(
            arm_metrics={'hybrid_mv84_large_cooc_oof': (0.75, 0.55, 0.90)},
            median_ms=42.0,
        )
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_g05_verdict'], 'rescues_missing_move_to_g05_bar')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 1b. beats_mv98_hybrid_below_g05_bar (via delta_pr_auc vs both)
        arms, diffs, lat = _make_verdict_inputs(
            diff_overrides={
                'hybrid_mv84_large_cooc_oof_minus_mv98_hybrid_trained_cooc_oof': ((0.02, 0.08), (-0.01, 0.05)),
                'hybrid_mv84_large_cooc_oof_minus_hybrid_oof': ((0.03, 0.09), (-0.01, 0.05)),
            },
            median_ms=100.0,
        )
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_g05_verdict'], 'beats_mv98_hybrid_below_g05_bar')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_per_section')

        # 1b-alt. beats_mv98_hybrid_below_g05_bar (via delta_recall_at_1ff vs both)
        arms, diffs, lat = _make_verdict_inputs(
            diff_overrides={
                'mv84_init_missing_large_cal_oof_minus_mv98_hybrid_trained_cooc_oof': ((-0.01, 0.05), (0.02, 0.08)),
                'mv84_init_missing_large_cal_oof_minus_hybrid_oof': ((-0.01, 0.05), (0.03, 0.09)),
            },
            median_ms=125.0,
        )
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_g05_verdict'], 'beats_mv98_hybrid_below_g05_bar')
        self.assertEqual(v['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 1c. beats_hybrid_oof_only_below_g05_bar
        arms, diffs, lat = _make_verdict_inputs(
            diff_overrides={
                'mv84_init_missing_large_minus_hybrid_oof': ((0.01, 0.05), (-0.02, 0.02)),
            },
        )
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_g05_verdict'], 'beats_hybrid_oof_only_below_g05_bar')

        # 1d. fails_to_beat_hybrid_oof
        arms, diffs, lat = _make_verdict_inputs()
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_g05_verdict'], 'fails_to_beat_hybrid_oof')
        self.assertEqual(v['mv84_init_missing_standalone_verdict'], 'no_standalone_gain_over_mv98_base')

        # 2a. mv84_large_beats_mv98_base_and_cooc
        arms, diffs, lat = _make_verdict_inputs(
            diff_overrides={
                'mv84_init_missing_large_cal_oof_minus_mv98_trained_modernbert_base': ((0.03, 0.09), (-0.01, 0.05)),
                'mv84_init_missing_large_cal_oof_minus_hybrid_oof': ((0.02, 0.07), (-0.01, 0.05)),
            },
        )
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_standalone_verdict'], 'mv84_large_beats_mv98_base_and_cooc')

        # 2b. mv84_large_beats_mv98_base_only
        arms, diffs, lat = _make_verdict_inputs(
            diff_overrides={
                'mv84_init_missing_large_minus_mv98_trained_modernbert_base': ((0.02, 0.06), (-0.01, 0.05)),
            },
        )
        v = m101.evaluate_verdicts(arms, diffs, lat)
        self.assertEqual(v['mv84_init_missing_standalone_verdict'], 'mv84_large_beats_mv98_base_only')

        # 3. Fail-closed latency validation
        for bad_val in (None, float('nan'), float('inf'), float('-inf'), 0.0, -1.0, True, False, '42.0'):
            arms, diffs, lat = _make_verdict_inputs(median_ms=bad_val)
            with self.assertRaises(ValueError):
                m101.evaluate_verdicts(arms, diffs, lat)


if __name__ == '__main__':
    unittest.main()
