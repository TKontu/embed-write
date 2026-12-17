"""Tests for MV-113: D-112 G-05 Multi-Seed (K=3 MV-84) & Document-Context Missing-Move Rescue."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g05_multiseed_docctx_missing_rescue as m113


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _make_synthetic_upstream_files(root: Path) -> dict[str, Path]:
    """Create minimal dummy upstream files with deliberately invalid JSON/NPY/safetensors bytes for Step-1 freeze."""
    mv84 = root / 'mv84'
    mv91 = root / 'mv91'
    mv93 = root / 'mv93'
    mv98 = root / 'mv98'
    mv101 = root / 'mv101'
    units = root / 'units' / 'units-sentence.jsonl'
    vecs = root / 'vectors'
    model = root / 'modernbert_large'

    for d in (mv84, mv91, mv93, mv98, mv101, units.parent, vecs, model):
        d.mkdir(parents=True, exist_ok=True)

    # Deliberately write non-JSON / non-NPY / non-safetensors bytes to prove Step-1 freeze NEVER parses them!
    for rel in m113.MV84_FILES:
        p = mv84 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'RAW-MV84-{rel}-NOT-JSON'.encode('utf-8'))
    (mv91 / 'results.json').write_bytes(b'RAW-MV91-NOT-JSON')
    (mv93 / 'results.json').write_bytes(b'RAW-MV93-NOT-JSON')
    for name in m113.MV98_FILES:
        (mv98 / name).write_bytes(f'RAW-MV98-{name}-NOT-JSON'.encode('utf-8'))
    for name in m113.MV101_FILES:
        (mv101 / name).write_bytes(f'RAW-MV101-{name}-NOT-JSON'.encode('utf-8'))
    units.write_bytes(b'RAW-UNITS-NOT-JSONL')
    (vecs / 'vectors-sentence.npy').write_bytes(b'RAW-NPY-NOT-A-VALID-ARRAY')
    (vecs / 'vectors-sentence.json').write_bytes(b'RAW-VECS-META-NOT-JSON')
    for name in m113.MODERNBERT_LARGE_FILES:
        (model / name).write_bytes(f'RAW-MODERNBERT-LARGE-{name}'.encode('utf-8'))

    return {
        'mv84_dir': mv84,
        'mv91_results_path': mv91 / 'results.json',
        'mv93_results_path': mv93 / 'results.json',
        'mv98_dir': mv98,
        'mv101_dir': mv101,
        'units_path': units,
        'vectors_dir': vecs,
        'model_dir': model,
    }


def _make_synthetic_sections(
    n_docs: int = 10,
    n_folds: int = 5,
    *,
    include_single_sec_doc: bool = True,
) -> tuple[list[dict], list[str], dict[str, int], list[tuple[str, str]]]:
    """Build synthetic 5-fold sections with 8 substantive roles and real-schema-matching fields."""
    rng = np.random.default_rng(11301)
    all_docs = [f'doc_{i:02d}' for i in range(n_docs)]
    fold_of_doc = {d: i % n_folds for i, d in enumerate(all_docs)}

    sections: list[dict] = []
    sec_order: list[tuple[str, str]] = []
    for d_i, doc in enumerate(all_docs):
        fold = fold_of_doc[doc]
        n_secs = 1 if (include_single_sec_doc and d_i == n_docs - 1) else 3
        for s_i in range(n_secs):
            sec_name = f'sec_{s_i}'
            sec_order.append((doc, sec_name))
            n_sents = 9 if s_i != 0 else 6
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
                p8[r_idx] = 0.80 + 0.01 * s_i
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
    return sections, all_docs, fold_of_doc, sec_order


def _make_verdict_inputs(
    *,
    full_arm_metrics: dict[str, tuple[object, object, object]] | None = None,
    ge8_arm_metrics: dict[str, tuple[object, object, object]] | None = None,
    full_diff_overrides: dict[str, tuple[tuple[object, object], tuple[object, object]]] | None = None,
    ge8_diff_overrides: dict[str, tuple[tuple[object, object], tuple[object, object]]] | None = None,
    k1_median_ms: object = 28.0,
    k3_median_ms: object = 82.0,
) -> tuple[dict, dict, dict, dict, dict]:
    def _arm(p50: object, r50: object, ff50: object) -> dict:
        return {
            'precision_at_r50': {'figure': p50},
            'recall_at_r50': {'figure': r50},
            'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
        }

    def _diff(pr_ci: tuple[object, object], r1_ci: tuple[object, object]) -> dict:
        return {
            'delta_pr_auc': {'figure': 0.0, 'ci_lo': pr_ci[0], 'ci_hi': pr_ci[1]},
            'delta_recall_at_1ff': {'figure': 0.0, 'ci_lo': r1_ci[0], 'ci_hi': r1_ci[1]},
        }

    primary_arms = m113.MV113_PRIMARY_ARMS
    baselines = (
        'mv101_hybrid_mv84_large_cooc_oof',
        'mv101_mv84_init_missing_large_cal_oof',
    )
    full_arms = {a: _arm(0.55, 0.50, 2.5) for a in primary_arms}
    ge8_arms = {a: _arm(0.58, 0.50, 2.3) for a in primary_arms}
    if full_arm_metrics:
        for a, vals in full_arm_metrics.items():
            full_arms[a] = _arm(*vals)
    if ge8_arm_metrics:
        for a, vals in ge8_arm_metrics.items():
            ge8_arms[a] = _arm(*vals)

    full_diffs: dict[str, dict] = {}
    ge8_diffs: dict[str, dict] = {}
    for a in primary_arms:
        for b in baselines:
            full_diffs[f'{a}_minus_{b}'] = _diff((-0.05, 0.05), (-0.05, 0.05))
            ge8_diffs[f'{a}_minus_{b}'] = _diff((-0.05, 0.05), (-0.05, 0.05))
    if full_diff_overrides:
        for k, (pr_ci, r1_ci) in full_diff_overrides.items():
            full_diffs[k] = _diff(pr_ci, r1_ci)
    if ge8_diff_overrides:
        for k, (pr_ci, r1_ci) in ge8_diff_overrides.items():
            ge8_diffs[k] = _diff(pr_ci, r1_ci)

    latency = {'k1_median_ms': k1_median_ms, 'k3_median_ms': k3_median_ms}
    return full_arms, full_diffs, ge8_arms, ge8_diffs, latency


class TestMv113MultiseedDocctxMissingRescue(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_forbids_np_load_and_weight_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv113-out'
            rec = root / 'prereg.json'

            with (
                mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')),
                mock.patch.object(
                    m113,
                    '_load_mv84_init_modernbert_large',
                    side_effect=AssertionError('model weight load forbidden in Step 1'),
                ),
            ):
                frz = m113.freeze(**paths, out=out, record_path=rec, expected_sha256=None)
                self.assertEqual(frz['row'], 'MV-113')
                self.assertFalse(frz['step2_run'])
                self.assertEqual(frz['gpu_fits_run'], 0)
                self.assertFalse(frz['model_weights_loaded'])
                self.assertFalse(frz['np_load_called'])
                self.assertFalse(frz['upstream_contents_read'])
                self.assertFalse(frz['mv91_results_parsed'])
                self.assertFalse(frz['mv93_results_parsed'])
                self.assertFalse(frz['mv98_results_parsed'])
                self.assertFalse(frz['mv101_results_parsed'])
                self.assertEqual(frz['cloud_spend_usd'], 0.0)
                self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
                self.assertEqual(
                    set(frz['upstream_sha256'].keys()),
                    {'mv84', 'mv91', 'mv93', 'mv98', 'mv101', 'v3_units', 'v3_vectors', 'modernbert_large'},
                )
                self.assertEqual(len(frz['upstream_sha256']['mv84']), 37)
                self.assertEqual(len(frz['upstream_sha256']['mv98']), 2)
                self.assertEqual(len(frz['upstream_sha256']['mv101']), 2)
                self.assertEqual(len(frz['upstream_sha256']['modernbert_large']), 5)
                self.assertEqual(frz['model_spec']['max_length'], 4096)
                self.assertEqual(frz['model_spec']['k_seeds_per_fold'], 3)
                self.assertEqual(frz['training_spec']['pos_weight'], 1.0)
                self.assertTrue(frz['training_spec']['gradient_checkpointing_train'])
                self.assertEqual(frz['seeds']['train_s84002_base'], 113002)
                self.assertEqual(frz['seeds']['train_s84003_base'], 113003)
                self.assertEqual(frz['seeds']['boot'], 113100)

                ver = m113.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
                self.assertTrue(ver['ok'])
                self.assertEqual(ver['files'], ['freeze.json'])

    def test_verify_freeze_refuses_tamper_extra_file_and_missing_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv113-out'
            rec = root / 'prereg.json'

            m113.freeze(**paths, out=out, record_path=rec, expected_sha256=None)

            # 1. Extra file in out dir must be refused
            extra = out / 'results.json'
            extra.write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m113.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            extra.unlink()

            # 2. Tampering mv101 upstream file must be refused
            mv101_npz = paths['mv101_dir'] / 'oof_predictions.npz'
            orig = mv101_npz.read_bytes()
            mv101_npz.write_bytes(b'TAMPERED-MV101')
            with self.assertRaises(SystemExit):
                m113.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            mv101_npz.write_bytes(orig)

            # 3. Tampering mv84 s84002 weights must be refused
            s2_ckpt = paths['mv84_dir'] / 'fold-0/shared-s84002.safetensors'
            orig_s2 = s2_ckpt.read_bytes()
            s2_ckpt.write_bytes(b'TAMPERED-S84002')
            with self.assertRaises(SystemExit):
                m113.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)
            s2_ckpt.write_bytes(orig_s2)

            # 4. Tampering preregistration record must be refused
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['cloud_spend_usd'] = 1.0
            _write_json(rec, rec_obj)
            with self.assertRaises(SystemExit):
                m113.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            # 5. Missing local ModernBERT-large directory must fail closed
            missing_paths = {**paths, 'model_dir': root / 'does_not_exist'}
            with self.assertRaises(SystemExit):
                m113.verify_inputs(**missing_paths, expected_sha256=None)

    def test_mv84_multiseed_fold_match_and_negative_refusals(self) -> None:
        mv84_map = {f'doc_{i:02d}': i % 5 for i in range(24)}
        full_map = dict(mv84_map)
        active_docs = [f'doc_{i:02d}' for i in range(23)]  # doc_23 has 0 eligible sections

        for k in range(5):
            train_docs = [d for d in active_docs if full_map[d] != k]
            val_docs = [d for d in active_docs if full_map[d] == k]
            for mv84_seed in (84002, 84003):
                ckpt_meta = {
                    'fold': k,
                    'arm': 'shared',
                    'seed': mv84_seed,
                    'plan_sha256': 'plan_abc',
                    'weights_sha256': f'weights_{k}_{mv84_seed}',
                }
                m113.assert_mv84_fold_match(
                    fold=k,
                    train_docs=train_docs,
                    val_docs=val_docs,
                    mv84_fold_of_doc=mv84_map,
                    ckpt_meta=ckpt_meta,
                    fold_of_doc=full_map,
                    expected_seed=mv84_seed,
                    expected_plan_sha256='plan_abc',
                    expected_weights_sha256=f'weights_{k}_{mv84_seed}',
                )

        f0_tr = [d for d in active_docs if full_map[d] != 0]
        f0_va = [d for d in active_docs if full_map[d] == 0]
        # Seed mismatch must fail closed
        with self.assertRaises(SystemExit):
            m113.assert_mv84_fold_match(
                0, f0_tr, f0_va, mv84_map,
                ckpt_meta={'fold': 0, 'arm': 'shared', 'seed': 84001, 'plan_sha256': 'p', 'weights_sha256': 'w'},
                fold_of_doc=full_map, expected_seed=84002, expected_plan_sha256='p', expected_weights_sha256='w',
            )
        # Cross-fold doc leakage must fail closed
        with self.assertRaises(SystemExit):
            m113.assert_mv84_fold_match(
                0, f0_tr + [f0_va[0]], f0_va, mv84_map, fold_of_doc=full_map, expected_seed=84002,
            )

    def test_docctx_features_zero_leakage_deletion_view_and_single_section_doc(self) -> None:
        sections, all_docs, fold_of_doc, sec_order = _make_synthetic_sections(
            n_docs=10, n_folds=5, include_single_sec_doc=True,
        )
        part_b = m113._compute_part_b_base_scores(sections, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5)
        docctx = m113.compute_docctx_features(sections, part_b, sec_order=sec_order)

        sec_by_key = {(s['doc'], s['section']): s for s in sections}
        n_pairs = len(part_b['y'])
        for key in ('log1p_n_sents_view', 'norm_sec_pos', 'other_sec_role_mean_prob', 'other_sec_role_max_prob'):
            self.assertEqual(docctx[key].shape, (n_pairs,))
            self.assertTrue(np.all(np.isfinite(docctx[key])))

        # 1. Check log1p_n_sents_view strictly uses deletion view for positives and intact view for negatives
        saw_pos = False
        saw_neg = False
        saw_single_sec = False
        for i in range(n_pairs):
            doc = part_b['docs'][i]
            sec_id = part_b['sections'][i]
            role = int(part_b['roles'][i])
            y_val = int(part_b['y'][i])
            sec = sec_by_key[(doc, sec_id)]
            intact_n = m113.count_sents_in_view(sec['paragraphs'], sec['sent_roles'], delete_role=None)
            del_n = m113.count_sents_in_view(sec['paragraphs'], sec['sent_roles'], delete_role=role)
            if y_val == 1:
                saw_pos = True
                self.assertLess(del_n, intact_n)
                self.assertAlmostEqual(docctx['log1p_n_sents_view'][i], math.log1p(del_n), places=12)
            else:
                saw_neg = True
                self.assertEqual(del_n, intact_n)
                self.assertAlmostEqual(docctx['log1p_n_sents_view'][i], math.log1p(intact_n), places=12)

            if doc == 'doc_09':
                # Single-section doc: norm_sec_pos == 0.0, other_sec_role_{mean,max}_prob == 0.0
                saw_single_sec = True
                self.assertEqual(docctx['norm_sec_pos'][i], 0.0)
                self.assertEqual(docctx['other_sec_role_mean_prob'][i], 0.0)
                self.assertEqual(docctx['other_sec_role_max_prob'][i], 0.0)
            else:
                # 3-section doc: norm_sec_pos in {0.0, 0.5, 1.0}
                expected_pos = int(sec_id.split('_')[1]) / 2.0
                self.assertAlmostEqual(docctx['norm_sec_pos'][i], expected_pos, places=12)

        self.assertTrue(saw_pos and saw_neg and saw_single_sec)

        # 2. Zero-leakage check on other_sec_role_{mean,max}_prob:
        # Perturbing section (doc_00, sec_1)'s own role_p8 MUST NOT change its own other_sec_role_{mean,max}_prob
        sections_pert = []
        for s in sections:
            s_copy = {**s, 'recs': [{**r, 'role_p8': r['role_p8'].copy()} for r in s['recs']]}
            if s_copy['doc'] == 'doc_00' and s_copy['section'] == 'sec_1':
                for r in s_copy['recs']:
                    r['role_p8'] = np.full(8, 0.99, dtype=np.float64)
            sections_pert.append(s_copy)
        docctx_pert = m113.compute_docctx_features(sections_pert, part_b, sec_order=sec_order)
        mask_d0_s1 = np.asarray(
            [d == 'doc_00' and sc == 'sec_1' for d, sc in zip(part_b['docs'], part_b['sections'])],
            dtype=bool,
        )
        self.assertTrue(np.any(mask_d0_s1))
        np.testing.assert_allclose(
            docctx['other_sec_role_mean_prob'][mask_d0_s1],
            docctx_pert['other_sec_role_mean_prob'][mask_d0_s1],
            atol=0.0, rtol=0.0,
        )
        np.testing.assert_allclose(
            docctx['other_sec_role_max_prob'][mask_d0_s1],
            docctx_pert['other_sec_role_max_prob'][mask_d0_s1],
            atol=0.0, rtol=0.0,
        )

        # 3. Zero-leakage check on train_fold_role_prior inside _fit_oof_logistic_with_fold_role_prior:
        # Perturbing y[folds == 2] MUST NOT change fold 2's fitted weights, intercept, mu, sigma, or predictions!
        rng = np.random.default_rng(11302)
        f1 = rng.normal(size=n_pairs)
        y_arr = part_b['y']
        folds_arr = part_b['folds']
        roles_arr = part_b['roles']
        base_feats = [
            f1,
            docctx['log1p_n_sents_view'],
            docctx['norm_sec_pos'],
            docctx['other_sec_role_mean_prob'],
            docctx['other_sec_role_max_prob'],
        ]
        preds_orig, info_orig = m113._fit_oof_logistic_with_fold_role_prior(
            base_feats, y_arr, roles_arr, folds_arr, n_folds=5, arm_name='test_docctx',
        )
        y_pert = y_arr.copy()
        y_pert[folds_arr == 2] = 1 - y_pert[folds_arr == 2]
        preds_pert, info_pert = m113._fit_oof_logistic_with_fold_role_prior(
            base_feats, y_pert, roles_arr, folds_arr, n_folds=5, arm_name='test_docctx',
        )
        self.assertEqual(info_orig['2']['intercept'], info_pert['2']['intercept'])
        self.assertEqual(info_orig['2']['weights'], info_pert['2']['weights'])
        self.assertEqual(info_orig['2']['mu'], info_pert['2']['mu'])
        self.assertEqual(info_orig['2']['sigma'], info_pert['2']['sigma'])
        self.assertEqual(info_orig['2']['role_priors'], info_pert['2']['role_priors'])
        np.testing.assert_allclose(preds_orig[folds_arr == 2], preds_pert[folds_arr == 2], atol=0.0, rtol=0.0)

    def test_end_to_end_synthetic_evaluate_parity_and_fail_closed_guards(self) -> None:
        from experiments import d112_5x_g05_operational_discovery as g05
        from experiments import d112_5x_g05_operational_rescue as rescue

        sections, all_docs, fold_of_doc, sec_order = _make_synthetic_sections(n_docs=10, n_folds=5)
        substantive_roles = [f'role_{i}' for i in range(8)]
        part_b = m113._compute_part_b_base_scores(sections, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5)

        rng = np.random.default_rng(11355)
        y_arr = part_b['y']
        folds_arr = part_b['folds']
        roles_arr = part_b['roles']
        orig_len_arr = part_b['orig_len']
        docs_list = part_b['docs']
        hyb_base = part_b['raw_scores']['hybrid_oof']

        mv98_logits = rng.normal(loc=np.where(y_arr == 1, 1.2, -1.0), scale=0.8)
        mv98_probs = g05._sigmoid(mv98_logits)
        mv98_hyb_probs, _ = m113._fit_oof_logistic(
            [hyb_base, mv98_probs], y_arr, folds_arr, n_folds=5, arm_name='mv98_hybrid_trained_cooc_oof',
        )

        s1_logits = rng.normal(loc=np.where(y_arr == 1, 2.0, -1.4), scale=0.7)
        s1_probs = g05._sigmoid(s1_logits)
        s1_cal_oof, _ = m113.fit_per_role_platt_oof(s1_logits, y_arr, roles_arr, folds_arr, n_folds=5)
        mv101_hyb2_oof, _ = m113._fit_oof_logistic(
            [hyb_base, s1_cal_oof], y_arr, folds_arr, n_folds=5, arm_name='hybrid_mv84_large_cooc_oof',
        )
        mv101_hyb3_oof, _ = m113._fit_oof_logistic(
            [hyb_base, mv98_probs, s1_cal_oof], y_arr, folds_arr, n_folds=5, arm_name='hybrid_mv84_large_mv98_cooc_oof',
        )

        s2_logits = s1_logits + rng.normal(0.0, 0.25, size=len(y_arr))
        s3_logits = s1_logits + rng.normal(0.0, 0.25, size=len(y_arr))
        seed_logits = np.vstack([s1_logits, s2_logits, s3_logits])
        seed_probs = g05._sigmoid(seed_logits)
        ens3_logits = seed_logits.mean(axis=0)
        ens3_probs = g05._sigmoid(ens3_logits)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_synthetic_upstream_files(root)
            out = root / 'mv113-out'
            rec = root / 'prereg.json'

            full_ref_scores = {
                **part_b['raw_scores'],
                'trained_modernbert_base': mv98_probs,
                'hybrid_trained_cooc_oof': mv98_hyb_probs,
                'mv98_trained_modernbert_base': mv98_probs,
                'mv98_hybrid_trained_cooc_oof': mv98_hyb_probs,
                'mv84_init_missing_large': s1_probs,
                'mv84_init_missing_large_cal_oof': s1_cal_oof,
                'hybrid_mv84_large_cooc_oof': mv101_hyb2_oof,
                'hybrid_mv84_large_mv98_cooc_oof': mv101_hyb3_oof,
            }
            full_ref_arms = {
                name: rescue.evaluate_oof_operational_metrics_safe(
                    sc, y_arr, docs_list, folds_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                    n_folds=5, bootstrap_draws=40, bootstrap_seed=m113.BOOT_SEED,
                )
                for name, sc in full_ref_scores.items()
            }
            ge8_mask = orig_len_arr >= 8
            ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
            ge8_ref_arms = {
                name: rescue.evaluate_oof_operational_metrics_safe(
                    sc[ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
                    all_docs=all_docs, fold_of_doc=fold_of_doc,
                    n_folds=5, bootstrap_draws=40, bootstrap_seed=m113.BOOT_SEED,
                )
                for name, sc in full_ref_scores.items()
            }

            _write_json(paths['mv91_results_path'], {
                'part_b_missing_move': {
                    'raw_prob': {'arms': {a: full_ref_arms[a] for a in m113.PART_B_BASE_ARMS}},
                },
            })
            _write_json(paths['mv93_results_path'], {
                'part_b_missing_move_rescue': {
                    'base_raw_prob': {'arms': {a: full_ref_arms[a] for a in m113.PART_B_BASE_ARMS}},
                    'policies': {a: {'len_gated_ge8': ge8_ref_arms[a]} for a in m113.MV93_GE8_PARITY_ARMS},
                },
            })
            _write_json(paths['mv98_dir'] / 'results.json', {
                'full_denominator': {'arms': full_ref_arms},
                'len_gated_ge8': {'arms': ge8_ref_arms},
            })
            _write_json(paths['mv101_dir'] / 'results.json', {
                'full_denominator': {'arms': full_ref_arms},
                'len_gated_ge8': {'arms': ge8_ref_arms},
            })
            for npz_path, lg_x, pr_x in (
                (paths['mv98_dir'] / 'oof_predictions.npz', mv98_logits, mv98_probs),
                (paths['mv101_dir'] / 'oof_predictions.npz', s1_logits, s1_probs),
            ):
                np.savez(
                    npz_path,
                    item_ids=np.asarray(part_b['item_ids']),
                    logits=lg_x,
                    probs=pr_x,
                    y=y_arr,
                    folds=folds_arr,
                    roles=roles_arr,
                    orig_len=orig_len_arr,
                    doc_ids=np.asarray(docs_list),
                    sec_ids=np.asarray(part_b['sections']),
                )

            m113.freeze(**paths, out=out, record_path=rec, expected_sha256=None)
            ver = m113.verify_freeze(out=out, **paths, record_path=rec, expected_sha256=None)

            def _save_mv113_npz(sl: np.ndarray, el: np.ndarray) -> None:
                sp = g05._sigmoid(sl)
                ep = g05._sigmoid(el)
                np.savez(
                    out / 'oof_predictions.npz',
                    item_ids=np.asarray(part_b['item_ids']),
                    seed_ids=np.asarray(m113.MV84_INIT_SEEDS, dtype=np.int64),
                    s84001_logits=sl[0],
                    s84001_probs=sp[0],
                    s84002_logits=sl[1],
                    s84002_probs=sp[1],
                    s84003_logits=sl[2],
                    s84003_probs=sp[2],
                    seed_logits=sl,
                    seed_probs=sp,
                    ens3_logits=el,
                    ens3_probs=ep,
                    logits=el,
                    probs=ep,
                    y=y_arr,
                    folds=folds_arr,
                    roles=roles_arr,
                    orig_len=orig_len_arr,
                    doc_ids=np.asarray(docs_list),
                    sec_ids=np.asarray(part_b['sections']),
                )

            _save_mv113_npz(seed_logits, ens3_logits)
            fit_summary = {
                'row': m113.ROW,
                'gate': m113.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'zero_doc_leakage_verified': True,
                'mv84_fold_doc_match_verified': True,
                'mv101_s84001_parity_verified': True,
                'n_pairs': len(y_arr),
                'n_folds': 5,
            }
            _write_json(out / 'fit_summary.json', fit_summary)
            _write_json(out / 'latency.json', {
                'row': m113.ROW,
                'gate': m113.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'k1_median_ms': 27.5,
                'k1_p95_ms': 48.2,
                'k1_mean_ms': 29.1,
                'k1_pct_under_100ms': 1.0,
                'k3_median_ms': 81.4,
                'k3_p95_ms': 132.0,
                'k3_mean_ms': 85.0,
                'k3_pct_under_100ms': 0.85,
                'peak_vram_mb': 3450.0,
            })

            with (
                mock.patch.object(
                    m113,
                    '_load_mv84_sections_for_part_b',
                    return_value=(sections, substantive_roles, all_docs, fold_of_doc),
                ),
                mock.patch.object(
                    m113,
                    '_load_mv84_sec_order',
                    return_value=sec_order,
                ),
            ):
                res = m113.evaluate(
                    out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40,
                )
                self.assertTrue(res['parity_check']['ok'])
                self.assertGreaterEqual(res['parity_check']['checked_fields'], 344)
                self.assertLessEqual(res['parity_check']['max_abs_diff'], m113.PARITY_ATOL)
                self.assertEqual(set(res['full_denominator']['arms'].keys()), set(m113.ALL_EVAL_ARMS))
                self.assertEqual(set(res['len_gated_ge8']['arms'].keys()), set(m113.ALL_EVAL_ARMS))
                self.assertEqual(len(res['per_role_breakdown']['hybrid_mv113_ens3_cooc_docctx_oof']), 8)

                for slice_key in ('full_denominator', 'len_gated_ge8'):
                    pdiffs = res[slice_key]['paired_diffs']
                    for p_arm in m113.MV113_PRIMARY_ARMS:
                        for b_arm in ('mv101_hybrid_mv84_large_cooc_oof', 'mv101_mv84_init_missing_large_cal_oof'):
                            dk = f'{p_arm}_minus_{b_arm}'
                            self.assertIn(dk, pdiffs)
                            for mk in ('delta_pr_auc', 'delta_recall_at_1ff', 'delta_precision_at_r50'):
                                self.assertIn(mk, pdiffs[dk])

                self.assertEqual(
                    set(res['verdicts'].keys()),
                    {
                        'mv113_missing_g05_full_verdict',
                        'mv113_missing_len_gated_verdict',
                        'mv113_multiseed_vs_docctx_verdict',
                        'trained_latency_viability_verdict',
                    },
                )
                self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_k1_and_k3')

                # Fail-closed guard: mv84_fold_doc_match_verified = False must refuse
                _write_json(out / 'fit_summary.json', {**fit_summary, 'mv84_fold_doc_match_verified': False})
                with self.assertRaises(SystemExit):
                    m113.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)

                # Fail-closed guard: zero_doc_leakage_verified = False must refuse
                _write_json(out / 'fit_summary.json', {**fit_summary, 'zero_doc_leakage_verified': False})
                with self.assertRaises(SystemExit):
                    m113.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)
                _write_json(out / 'fit_summary.json', fit_summary)

                # Fail-closed guard: s84001 mismatch vs mv101/oof_predictions.npz must refuse
                bad_sl = seed_logits.copy()
                bad_sl[0, 0] += 0.1
                _save_mv113_npz(bad_sl, bad_sl.mean(axis=0))
                with self.assertRaises(SystemExit):
                    m113.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)

                # Fail-closed guard: ens3 != mean(seed_logits) must refuse
                _save_mv113_npz(seed_logits, ens3_logits + 0.05)
                with self.assertRaises(SystemExit):
                    m113.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)
                _save_mv113_npz(seed_logits, ens3_logits)

                # Fail-closed guard: mv101 parity mismatch must refuse
                bad_mv101 = json.loads((paths['mv101_dir'] / 'results.json').read_text(encoding='utf-8'))
                bad_mv101['full_denominator']['arms']['hybrid_mv84_large_cooc_oof']['pr_auc']['figure'] += 0.05
                _write_json(paths['mv101_dir'] / 'results.json', bad_mv101)
                with self.assertRaises(SystemExit):
                    m113.evaluate(out=out, **paths, record_path=rec, expected_sha256=None, bootstrap_draws=40)

    def test_evaluate_verdicts_all_4_axes_and_fail_closed_inputs(self) -> None:
        # 1. Rescues G-05 on full + clears on len_gated + both multiseed & docctx help + under_100ms_k1_and_k3
        fa, fd, ga, gd, lat = _make_verdict_inputs(
            full_arm_metrics={'hybrid_mv113_ens3_cooc_docctx_oof': (0.72, 0.51, 0.95)},
            ge8_arm_metrics={'hybrid_mv113_ens3_cooc_docctx_oof': (0.76, 0.52, 0.85)},
            full_diff_overrides={
                'hybrid_mv113_ens3_cooc_oof_minus_mv101_hybrid_mv84_large_cooc_oof': ((0.01, 0.04), (-0.01, 0.02)),
                'hybrid_mv101_s1_cooc_docctx_oof_minus_mv101_hybrid_mv84_large_cooc_oof': ((0.02, 0.06), (0.01, 0.04)),
            },
            k1_median_ms=30.0,
            k3_median_ms=100.0,
        )
        v = m113.evaluate_verdicts(fa, fd, ga, gd, lat)
        self.assertEqual(v['mv113_missing_g05_full_verdict'], 'rescues_missing_move_to_g05_bar')
        self.assertEqual(v['mv113_missing_len_gated_verdict'], 'clears_g05_bar_on_len_gated')
        self.assertEqual(v['mv113_multiseed_vs_docctx_verdict'], 'both_multiseed_and_docctx_help')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_k1_and_k3')

        # 2. Below G-05 bar, beats mv101 on full (via delta_recall_at_1ff) & len_gated (via delta_pr_auc),
        #    docctx helps alone, under_100ms_k1_only
        fa, fd, ga, gd, lat = _make_verdict_inputs(
            full_diff_overrides={
                'hybrid_mv101_s1_cooc_docctx_oof_minus_mv101_hybrid_mv84_large_cooc_oof': ((0.01, 0.05), (0.02, 0.06)),
            },
            ge8_diff_overrides={
                'hybrid_mv113_ens3_cooc_docctx_oof_minus_mv101_hybrid_mv84_large_cooc_oof': ((0.01, 0.04), (-0.02, 0.02)),
            },
            k1_median_ms=35.0,
            k3_median_ms=105.0,
        )
        v = m113.evaluate_verdicts(fa, fd, ga, gd, lat)
        self.assertEqual(v['mv113_missing_g05_full_verdict'], 'beats_mv101_hybrid_below_g05_bar')
        self.assertEqual(v['mv113_missing_len_gated_verdict'], 'beats_mv101_on_len_gated_below_bar')
        self.assertEqual(v['mv113_multiseed_vs_docctx_verdict'], 'multiseed_or_docctx_helps_alone')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_k1_only')

        # 3. Multiseed helps alone + above_100ms_per_section + no_gain_on_len_gated
        fa, fd, ga, gd, lat = _make_verdict_inputs(
            full_diff_overrides={
                'hybrid_mv113_ens3_cooc_oof_minus_mv101_hybrid_mv84_large_cooc_oof': ((0.005, 0.03), (-0.01, 0.02)),
            },
            k1_median_ms=105.0,
            k3_median_ms=310.0,
        )
        v = m113.evaluate_verdicts(fa, fd, ga, gd, lat)
        self.assertEqual(v['mv113_missing_g05_full_verdict'], 'beats_mv101_hybrid_below_g05_bar')
        self.assertEqual(v['mv113_missing_len_gated_verdict'], 'no_gain_on_len_gated')
        self.assertEqual(v['mv113_multiseed_vs_docctx_verdict'], 'multiseed_or_docctx_helps_alone')
        self.assertEqual(v['trained_latency_viability_verdict'], 'above_100ms_per_section')

        # 4. All null / no gain
        fa, fd, ga, gd, lat = _make_verdict_inputs(k1_median_ms=25.0, k3_median_ms=75.0)
        v = m113.evaluate_verdicts(fa, fd, ga, gd, lat)
        self.assertEqual(v['mv113_missing_g05_full_verdict'], 'no_gain_over_mv101_hybrid')
        self.assertEqual(v['mv113_missing_len_gated_verdict'], 'no_gain_on_len_gated')
        self.assertEqual(v['mv113_multiseed_vs_docctx_verdict'], 'neither_improves_over_mv101')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_k1_and_k3')

        # 5. Fail-closed on None / NaN / inf / -inf / <= 0 / bool / non-numeric latency
        for bad_val in (None, math.nan, math.inf, -math.inf, 0.0, -1.0, True, False, '50.0'):
            fa, fd, ga, gd, lat = _make_verdict_inputs(k1_median_ms=bad_val, k3_median_ms=70.0)
            with self.assertRaises(ValueError):
                m113.evaluate_verdicts(fa, fd, ga, gd, lat)
            fa, fd, ga, gd, lat = _make_verdict_inputs(k1_median_ms=25.0, k3_median_ms=bad_val)
            with self.assertRaises(ValueError):
                m113.evaluate_verdicts(fa, fd, ga, gd, lat)

        # 6. Fail-closed on bool / NaN / inf / None in arm metrics and paired diffs (must NOT trigger rescue/beat)
        for bad_val in (None, math.nan, math.inf, -math.inf, True, False):
            fa, fd, ga, gd, lat = _make_verdict_inputs(
                full_arm_metrics={'hybrid_mv113_ens3_cooc_docctx_oof': (bad_val, 0.55, 0.9)},
                full_diff_overrides={
                    'hybrid_mv113_ens3_cooc_oof_minus_mv101_hybrid_mv84_large_cooc_oof': ((bad_val, 0.1), (bad_val, 0.1)),
                },
            )
            v = m113.evaluate_verdicts(fa, fd, ga, gd, lat)
            self.assertEqual(v['mv113_missing_g05_full_verdict'], 'no_gain_over_mv101_hybrid')
            self.assertEqual(v['mv113_multiseed_vs_docctx_verdict'], 'neither_improves_over_mv101')


if __name__ == '__main__':
    unittest.main()
