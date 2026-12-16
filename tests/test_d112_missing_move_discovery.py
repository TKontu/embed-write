"""Tests for MV-87 Step 1: D-112 v3 Stage-1 Missing-Move & Section Move-Composition Discovery (D-034)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_missing_move_discovery as mm
from tests.test_d112_placement_discovery import (
    MARKS_9,
    ROLES_9,
    _build_synthetic_fixture as _build_mv85_fixture,
    _sha256_file,
    _write_json,
    _write_jsonl,
)


def _build_mv87_fixture(
    root: Path,
    *,
    mv75_role_fn,
    mv82_role_fn,
    vec_fn=None,
    dim: int = 16,
    n_docs_mv75: int = 10,
    n_docs_mv82: int = 5,
    sections_per_doc_mv75: int = 4,
    sections_per_doc_mv82: int = 4,
    drop_unit_row: bool = False,
    duplicate_unit_row: bool = False,
    label_sentinel: str | None = None,
) -> dict:
    """Build a complete synthetic MV-87 fixture (MV-75/76/78/82/33 + units + BGE vectors)."""
    fx = _build_mv85_fixture(
        root,
        mv75_role_fn=mv75_role_fn,
        mv82_role_fn=mv82_role_fn,
        n_docs_mv75=n_docs_mv75,
        n_docs_mv82=n_docs_mv82,
        sections_per_doc_mv75=sections_per_doc_mv75,
        sections_per_doc_mv82=sections_per_doc_mv82,
        label_sentinel=label_sentinel,
    )
    mv87_out = root / 'mv87'
    record_path = root / 'mv87_prereg.json'
    units_path = root / 'epistemic-corpus-v3' / 'units' / 'units-sentence.jsonl'
    vectors_dir = root / 'epistemic-dims' / 'v3-vectors'
    vectors_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(87001)
    units_rows: list[dict] = []
    vecs: list[np.ndarray] = []

    def _add_sections(sec_path: Path, split_tag: str) -> None:
        with sec_path.open('r', encoding='utf-8') as fh:
            for s_ord, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                doc = obj['doc']
                d_idx = int(doc.split('-')[1])
                for p_idx, para in enumerate(obj['paragraphs']):
                    for k_idx, text in enumerate(para['frame']):
                        units_rows.append({
                            'area': 'area-a',
                            'doc': f'Title {doc}',
                            'doc_id': doc,
                            'members': [],
                            'pos': 0.5,
                            'text': text,
                            'type': 'sentence',
                        })
                        if vec_fn is not None:
                            v = np.asarray(
                                vec_fn(split_tag, d_idx, s_ord, p_idx, k_idx, dim, rng),
                                dtype=np.float64,
                            )
                        else:
                            v = rng.normal(0.0, 1.0, size=dim)
                        vecs.append(v.astype(np.float32))

    _add_sections(fx['mv75_dir'] / 'sections_compat.jsonl', 'mv75')
    _add_sections(fx['mv82_dir'] / 'sections_compat.jsonl', 'mv82')

    # Add 2 background sentences per doc so doc-mean differs from eligible-only mean
    for d_idx in range(n_docs_mv75):
        doc = f'doc-{d_idx:02d}'
        for bg_i in range(2):
            units_rows.append({
                'area': 'area-a',
                'doc': f'Title {doc}',
                'doc_id': doc,
                'members': [],
                'pos': 0.1,
                'text': f'Background corpus sentence {doc} {bg_i}.',
                'type': 'sentence',
            })
            vecs.append(rng.normal(0.0, 0.2, size=dim).astype(np.float32))

    if drop_unit_row and units_rows:
        units_rows = units_rows[1:]
        vecs = vecs[1:]
    if duplicate_unit_row and units_rows:
        units_rows.append(dict(units_rows[0]))
        vecs.append(vecs[0].copy())

    _write_jsonl(units_path, units_rows)
    vec_mat = np.stack(vecs, axis=0).astype(np.float32)
    vec_npy = vectors_dir / 'vectors-sentence.npy'
    np.save(vec_npy, vec_mat)
    vec_meta = {
        'units_sha256': _sha256_file(units_path),
        'model': 'BAAI/bge-m3',
        'done': len(units_rows),
        'vectors_sha256': _sha256_file(vec_npy),
    }
    _write_json(vectors_dir / 'vectors-sentence.json', vec_meta)

    return {
        **fx,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'out_dir': mv87_out,
        'record_path': record_path,
    }


def _logistic_grad_norm(X: np.ndarray, y: np.ndarray, b: float, w: np.ndarray, lam: np.ndarray) -> float:
    eta = b + X @ w
    p = np.where(eta >= 0.0, 1.0 / (1.0 + np.exp(-eta)), np.exp(eta) / (1.0 + np.exp(eta)))
    r = p - y
    gb = float(np.sum(r))
    gw = X.T @ r + lam * w
    return float(max(abs(gb), float(np.max(np.abs(gw))) if gw.size else 0.0))


def _naive_mann_whitney_auc(pos_scores: list[float], neg_scores: list[float], tie_atol: float = 1e-12) -> float:
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for ps in pos_scores:
        for ns in neg_scores:
            diff = ps - ns
            if diff > tie_atol:
                wins += 1.0
            elif abs(diff) <= tie_atol:
                wins += 0.5
    return wins / total


class TestD112MissingMoveDiscovery(unittest.TestCase):
    def test_fit_logistic_l2_optimality_woodbury_parity_and_constant_labels(self) -> None:
        """Pure-NumPy Newton-IRLS reaches <= 1e-11 grad, unpenalized intercept, exact Woodbury parity, constant labels."""
        rng = np.random.default_rng(42)

        # 1. Primal optimality with non-uniform lambda_vec and unpenalized intercept
        X_small = rng.normal(0.0, 1.0, size=(40, 15))
        y_small = (X_small[:, 0] - 0.8 * X_small[:, 1] + 0.5 > 0.0).astype(np.float64)
        lam_small = np.array([1.0] + [10.0] * 14, dtype=np.float64)
        model_small = mm.fit_logistic_l2(X_small, y_small, lam=lam_small, solver='primal')
        gnorm_small = _logistic_grad_norm(X_small, y_small, model_small['b'], model_small['w'], lam_small)
        self.assertLessEqual(gnorm_small, 1e-11)
        # Intercept unpenalized => sum(p - y) == 0 to <= 1e-11
        logits_small = mm.predict_logistic_l2(model_small, X_small)
        probs_small = 1.0 / (1.0 + np.exp(-logits_small))
        self.assertLessEqual(abs(float(np.sum(probs_small - y_small))), 1e-11)

        # 2. Exact primal-vs-Woodbury parity on synthetic N < D matrix with non-uniform lambda_vec
        X_wide = rng.normal(0.0, 0.5, size=(24, 90))
        y_wide = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(24)], dtype=np.float64)
        lam_wide = np.array([1.0] + [10.0] * 89, dtype=np.float64)
        m_primal = mm.fit_logistic_l2(X_wide, y_wide, lam=lam_wide, solver='primal')
        m_wood = mm.fit_logistic_l2(X_wide, y_wide, lam=lam_wide, solver='woodbury')
        self.assertLessEqual(
            _logistic_grad_norm(X_wide, y_wide, m_wood['b'], m_wood['w'], lam_wide), 1e-11,
        )
        self.assertLessEqual(abs(m_primal['b'] - m_wood['b']), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(m_primal['w'] - m_wood['w']))), 1e-12)

        # 3. Constant-label edge cases (all 0 and all 1)
        m_zero = mm.fit_logistic_l2(X_small, np.zeros(40, dtype=np.float64), lam=1.0)
        self.assertEqual(m_zero['b'], -20.0)
        self.assertTrue(np.all(m_zero['w'] == 0.0))

        m_one = mm.fit_logistic_l2(X_small, np.ones(40, dtype=np.float64), lam=1.0)
        self.assertEqual(m_one['b'], 20.0)
        self.assertTrue(np.all(m_one['w'] == 0.0))

    def test_move_features_onehot_parity_zero_leakage_and_auc(self) -> None:
        """Unified soft formulas equal binary presence/share on one-hot; S_{-r} has zero role-r leakage; exact AUC."""
        # Build a synthetic section with roles {0, 2, 5} (4 sentences: 0, 0, 2, 5)
        onehot_p = np.zeros((4, 8), dtype=np.float64)
        for i, r in enumerate((0, 0, 2, 5)):
            onehot_p[i, r] = 1.0
        disc_roles = np.array([0, 0, 2, 5], dtype=np.int64)

        # Strip target role r = 0 -> S_{-0} has sentences [2, 5] (length 2)
        keep_mask = disc_roles != 0
        self.assertEqual(int(np.sum(keep_mask)), 2)
        self.assertTrue(np.all(disc_roles[keep_mask] != 0))
        sub_p = onehot_p[keep_mask]

        feat = mm._move_cooc_features(sub_p, target_role=0)
        self.assertEqual(feat.shape, (15,))
        self.assertAlmostEqual(feat[0], math.log1p(2.0), places=12)
        # Other roles j in (1, 2, 3, 4, 5, 6, 7): roles 2 and 5 are present (indices 1 and 4 in other_roles)
        expected_present = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        expected_share = [0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0]
        np.testing.assert_allclose(feat[1:8], expected_present, atol=1e-12)
        np.testing.assert_allclose(feat[8:15], expected_share, atol=1e-12)

        # Soft probability check: 2 sentences with p_j = [0.2, 0.5] -> present = 1 - 0.8*0.5 = 0.6, share = 0.35
        soft_p = np.zeros((2, 8), dtype=np.float64)
        soft_p[0, 1] = 0.2
        soft_p[1, 1] = 0.5
        feat_soft = mm._move_cooc_features(soft_p, target_role=0)
        self.assertAlmostEqual(feat_soft[1], 0.6, places=12)
        self.assertAlmostEqual(feat_soft[8], 0.35, places=12)

        # Exact Mann-Whitney AUC parity with ties
        pos = [0.9, 0.5, 0.5, 0.2]
        neg = [0.5, 0.3, 0.1]
        expected_auc = _naive_mann_whitney_auc(pos, neg)
        scores = np.array(pos + neg, dtype=np.float64)
        labels = np.array([1, 1, 1, 1, 0, 0, 0], dtype=np.int64)
        doc_idx = np.array([0, 0, 1, 1, 0, 1, 1], dtype=np.int64)
        u_win, u_tot = mm._build_doc_auc_matrices(scores, labels, doc_idx, n_docs=2)
        ones = np.ones(2, dtype=np.float64)
        got_auc = float((ones @ u_win @ ones) / (ones @ u_tot @ ones))
        self.assertAlmostEqual(got_auc, expected_auc, places=15)

    def test_synthetic_end_to_end_run_nested_hybrid_and_bootstrap(self) -> None:
        """End-to-end run on synthetic multi-doc/fold data: informative move_cooc vs noisy high-dim bge_topic."""
        # Construct deterministic co-occurrence pairs across 8 substantive roles:
        # Type A sections: roles {0, 1, 2} always co-occur together
        # Type B sections: roles {3, 4, 5} always co-occur together
        # Type C sections: roles {6, 7, 0} always co-occur together
        # Type D sections: roles {1, 4, 7} always co-occur together
        section_role_templates = (
            (0, 1, 2, 0, 1, 2),
            (3, 4, 5, 3, 4, 5),
            (6, 7, 0, 6, 7, 0),
            (1, 4, 7, 1, 4, 7),
        )

        def _role_fn(_doc_idx: int, sec_idx: int, para_idx: int, sent_idx: int) -> str:
            tmpl = section_role_templates[sec_idx % len(section_role_templates)]
            r_idx = tmpl[(para_idx * 3 + sent_idx) % len(tmpl)]
            return ROLES_9[r_idx]

        # High-dim pure-noise BGE vectors (dim=96 > N_train_sections) to test Woodbury & inner-LOFO anti-overfitting
        def _noisy_vec_fn(_split, _d_idx, _s_ord, _p_idx, _k_idx, dim, rng):
            return rng.normal(0.0, 1.0, size=dim)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_mv87_fixture(
                root,
                mv75_role_fn=_role_fn,
                mv82_role_fn=_role_fn,
                vec_fn=_noisy_vec_fn,
                dim=96,
                n_docs_mv75=10,
                n_docs_mv82=5,
                sections_per_doc_mv75=4,
                sections_per_doc_mv82=4,
            )
            mm.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                out=fx['out_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )
            vf = mm.verify_freeze(
                out=fx['out_dir'],
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )
            self.assertTrue(vf['ok'])

            res = mm.run(
                out=fx['out_dir'],
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
                bootstrap_draws=200,
            )

            # Check structure across all 10 arms
            t75 = res['mv75_teacher']
            t78 = res['mv78_teacher']
            self.assertGreater(t75['task_a']['move_cooc']['missing_pair_acc']['figure'], 0.85)
            self.assertGreater(t78['task_a']['move_cooc']['missing_pair_acc']['figure'], 0.85)
            self.assertGreater(t75['task_a']['paired_diffs']['move_minus_base']['ci_lo'], 0.0)
            self.assertGreater(t75['task_b']['move_cooc']['presence_macro_auc']['figure'], 0.85)

            # Inner-LOFO must prevent high-dim bge_topic overfitting and recover w_star > 0
            w_stars = [t75['oof_fold_params'][str(k)]['w_star'] for k in range(mm.N_FOLDS)]
            self.assertTrue(all(w > 0.0 for w in w_stars), f'expected all w_star > 0, got {w_stars}')
            self.assertGreater(t75['task_a']['hybrid_oof']['missing_pair_acc']['figure'], 0.80)
            self.assertIn('hybrid_fixed_050', t75['task_a'])
            self.assertEqual(len(t75['task_b']['move_cooc']['per_role_auc']), mm.SUBSTANTIVE_ROLES)
            self.assertEqual(set(t75['task_a']['paired_diffs']), {d[0] for d in mm.PAIRED_DIFF_SPECS})
            self.assertEqual(set(t75['task_b']['paired_diffs']), {d[0] for d in mm.PAIRED_DIFF_SPECS})

            # Verify all 8 student arms exist
            for split_key in ('mv78_student', 'mv75_student_oof_diagnostic'):
                for scope in ('all_student_eligible', 'teacher_eligible'):
                    for mode in ('mv76_hard', 'mv76_soft'):
                        arm = res[split_key][scope][mode]
                        self.assertIn('task_a', arm)
                        self.assertIn('task_b', arm)

            self.assertEqual(res['verdicts']['move_vs_base_verdict'], 'move_cooc_beats_base_rate')
            self.assertEqual(res['verdicts']['topic_vs_move_verdict'], 'move_beats_topic')
            self.assertEqual(res['verdicts']['hybrid_vs_topic_verdict'], 'moves_add_beyond_topic')

    def test_evaluate_verdicts_exhaustive_all_four_axes(self) -> None:
        """All branches of all 4 verdict axes are reachable, including None/NaN boundaries."""
        # Axis 1: move_vs_base_verdict
        v1 = mm.evaluate_verdicts(
            mv75_move_minus_base_ci_lo=0.05, mv75_move_minus_base_ci_hi=0.15, mv78_move_minus_base_delta=0.04,
            mv75_topic_minus_move_ci_lo=-0.02, mv75_topic_minus_move_ci_hi=0.02, mv78_topic_minus_move_delta=0.0,
            mv75_hybrid_minus_topic_ci_lo=-0.01, mv75_hybrid_minus_topic_ci_hi=0.01, mv78_hybrid_minus_topic_delta=0.0,
            mv78_student_move_minus_base_ci_lo=-0.02, mv78_student_move_minus_base_ci_hi=0.03,
        )
        self.assertEqual(v1['move_vs_base_verdict'], 'move_cooc_beats_base_rate')
        self.assertEqual(v1['topic_vs_move_verdict'], 'comparable_or_mixed')
        self.assertEqual(v1['hybrid_vs_topic_verdict'], 'moves_redundant_or_marginal_vs_topic')
        self.assertEqual(v1['student_missing_transfer_verdict'], 'student_weak_or_mixed_externally')

        v2 = mm.evaluate_verdicts(
            mv75_move_minus_base_ci_lo=-0.10, mv75_move_minus_base_ci_hi=-0.02, mv78_move_minus_base_delta=0.01,
            mv75_topic_minus_move_ci_lo=0.02, mv75_topic_minus_move_ci_hi=0.08, mv78_topic_minus_move_delta=0.03,
            mv75_hybrid_minus_topic_ci_lo=0.01, mv75_hybrid_minus_topic_ci_hi=0.05, mv78_hybrid_minus_topic_delta=0.02,
            mv78_student_move_minus_base_ci_lo=0.01, mv78_student_move_minus_base_ci_hi=0.09,
        )
        self.assertEqual(v2['move_vs_base_verdict'], 'move_cooc_hurts_vs_base_rate')
        self.assertEqual(v2['topic_vs_move_verdict'], 'topic_beats_move')
        self.assertEqual(v2['hybrid_vs_topic_verdict'], 'moves_add_beyond_topic')
        self.assertEqual(v2['student_missing_transfer_verdict'], 'student_transfers_missing_moves')

        v3 = mm.evaluate_verdicts(
            mv75_move_minus_base_ci_lo=0.01, mv75_move_minus_base_ci_hi=0.05, mv78_move_minus_base_delta=-0.01,
            mv75_topic_minus_move_ci_lo=-0.08, mv75_topic_minus_move_ci_hi=-0.02, mv78_topic_minus_move_delta=-0.03,
            mv75_hybrid_minus_topic_ci_lo=-0.05, mv75_hybrid_minus_topic_ci_hi=-0.01, mv78_hybrid_minus_topic_delta=0.02,
            mv78_student_move_minus_base_ci_lo=-0.09, mv78_student_move_minus_base_ci_hi=-0.01,
        )
        self.assertEqual(v3['move_vs_base_verdict'], 'move_cooc_marginal_or_mixed')
        self.assertEqual(v3['topic_vs_move_verdict'], 'move_beats_topic')
        self.assertEqual(v3['hybrid_vs_topic_verdict'], 'moves_hurt_topic')
        self.assertEqual(v3['student_missing_transfer_verdict'], 'student_hurts_vs_base')

        # None / NaN boundaries fall through safely to mixed/neutral defaults
        v_nan = mm.evaluate_verdicts(
            mv75_move_minus_base_ci_lo=None, mv75_move_minus_base_ci_hi=float('nan'), mv78_move_minus_base_delta=None,
            mv75_topic_minus_move_ci_lo=None, mv75_topic_minus_move_ci_hi=None, mv78_topic_minus_move_delta=float('nan'),
            mv75_hybrid_minus_topic_ci_lo=None, mv75_hybrid_minus_topic_ci_hi=None, mv78_hybrid_minus_topic_delta=None,
            mv78_student_move_minus_base_ci_lo=float('nan'), mv78_student_move_minus_base_ci_hi=None,
        )
        self.assertEqual(v_nan['move_vs_base_verdict'], 'move_cooc_marginal_or_mixed')
        self.assertEqual(v_nan['topic_vs_move_verdict'], 'comparable_or_mixed')
        self.assertEqual(v_nan['hybrid_vs_topic_verdict'], 'moves_redundant_or_marginal_vs_topic')
        self.assertEqual(v_nan['student_missing_transfer_verdict'], 'student_weak_or_mixed_externally')

    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        """Step 1 freeze and verify-freeze NEVER call np.load, NEVER read labels, and write strictly 1 file."""
        def _unused_role_fn(_d, _s, _p, _k):
            return ROLES_9[0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_mv87_fixture(
                root,
                mv75_role_fn=_unused_role_fn,
                mv82_role_fn=_unused_role_fn,
                label_sentinel='FORBIDDEN_LABEL_SENTINEL',
            )
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz_ret = mm.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=fx['out_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
                vf_ret = mm.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )

            self.assertEqual(frz_ret['files'], ['freeze.json'])
            self.assertEqual(vf_ret['files'], ['freeze.json'])
            self.assertFalse(frz_ret['step2_run'])
            self.assertFalse(frz_ret['predictions_npz_loaded'])
            self.assertFalse(frz_ret['vectors_npy_loaded'])
            self.assertFalse(frz_ret['labels_inspected'])
            self.assertEqual(frz_ret['cloud_spend_usd'], 0.0)
            self.assertTrue(vf_ret['ok'])

            frz_disk = json.loads((fx['out_dir'] / 'freeze.json').read_text(encoding='utf-8'))
            self.assertFalse(frz_disk['step2_run'])
            self.assertFalse(frz_disk['predictions_npz_loaded'])
            self.assertFalse(frz_disk['vectors_npy_loaded'])
            self.assertFalse(frz_disk['labels_inspected'])
            self.assertNotIn('FORBIDDEN_LABEL_SENTINEL', json.dumps(frz_disk))

    def test_fail_closed_tamper_and_bijection_detection(self) -> None:
        """Fail-closed refusals on mutated upstream, mutated freeze, missing/dup bijection, and extra Step 1 file."""
        def _role_fn(_d, _s, p_idx, _k):
            return ROLES_9[p_idx % 8]

        # 1. Missing unit row -> bijection refused
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_mv87_fixture(
                Path(tmp), mv75_role_fn=_role_fn, mv82_role_fn=_role_fn, drop_unit_row=True,
            )
            with self.assertRaises(SystemExit):
                mm.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        # 2. Duplicate unit row -> bijection refused
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_mv87_fixture(
                Path(tmp), mv75_role_fn=_role_fn, mv82_role_fn=_role_fn, duplicate_unit_row=True,
            )
            with self.assertRaises(SystemExit):
                mm.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        # 3. Extra file, mutated freeze.json, mutated upstream hash
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_mv87_fixture(Path(tmp), mv75_role_fn=_role_fn, mv82_role_fn=_role_fn)
            mm.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            # Unexpected extra file in out_dir
            extra = fx['out_dir'] / 'extra.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mm.verify_freeze(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'], record_path=fx['record_path'], expected_sha256=None,
                )
            extra.unlink()

            # Mutated freeze.json
            frz_path = fx['out_dir'] / 'freeze.json'
            orig_frz = frz_path.read_text(encoding='utf-8')
            mut_frz = json.loads(orig_frz)
            mut_frz['bootstrap_draws'] = 999
            _write_json(frz_path, mut_frz)
            with self.assertRaises(SystemExit):
                mm.verify_freeze(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'], record_path=fx['record_path'], expected_sha256=None,
                )
            frz_path.write_text(orig_frz, encoding='utf-8')

            # Mutated upstream file
            (fx['mv75_dir'] / 'results.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mm.verify_freeze(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'], record_path=fx['record_path'], expected_sha256=None,
                )
            with self.assertRaises(SystemExit):
                mm.run(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'],
                    units_path=fx['units_path'], vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'], record_path=fx['record_path'], expected_sha256=None,
                    bootstrap_draws=50,
                )

    def test_bge_topic_scale_convergence_fail_closed_guards_and_sigmoid(self) -> None:
        """Regression: realistic bge_topic (N=128, D=1025) converges with Woodbury parity; fail-closed guards; no sigmoid warnings."""
        n_samples = 128
        n_dims = 1025
        lam_topic = np.empty(n_dims, dtype=np.float64)
        lam_topic[0] = mm.LAMBDA_LEN
        lam_topic[1:] = mm.LAMBDA_TOPIC

        # 1. Realistic MV-87 bge_topic scale across multiple seeds (reproduces Armijo +1e-15 ULP stall on pre-fix code)
        for seed in range(8):
            rng = np.random.default_rng(87000 + seed)
            raw_len = rng.normal(0.0, 1.0, size=(n_samples, 1))
            raw_len = (raw_len - np.mean(raw_len)) / np.std(raw_len)
            raw_vec = rng.normal(0.0, 1.0, size=(n_samples, n_dims - 1))
            raw_vec /= np.linalg.norm(raw_vec, axis=1, keepdims=True)
            X = np.hstack([raw_len, raw_vec])
            y = (rng.uniform(0.0, 1.0, size=n_samples) < 0.35).astype(np.float64)

            m_wood = mm.fit_logistic_l2(X, y, lam=lam_topic, solver='woodbury')
            self.assertTrue(m_wood['converged'], f'seed {seed}: woodbury did not converge (grad_norm={m_wood["grad_norm"]})')
            self.assertLessEqual(m_wood['grad_norm'], 1e-12)
            self.assertLessEqual(
                _logistic_grad_norm(X, y, m_wood['b'], m_wood['w'], lam_topic), 1e-12,
            )

            if seed == 0:
                m_primal = mm.fit_logistic_l2(X, y, lam=lam_topic, solver='primal')
                self.assertTrue(m_primal['converged'])
                self.assertLessEqual(m_primal['grad_norm'], 1e-12)
                self.assertLessEqual(abs(m_primal['b'] - m_wood['b']), 1e-12)
                self.assertLessEqual(float(np.max(np.abs(m_primal['w'] - m_wood['w']))), 1e-12)

        # 2. fit_fold_models fails closed (SystemExit) if any solver model returns converged=False
        dummy_sec = {
            'doc': 'doc-00',
            'fold': 0,
            'present_roles': (0, 1),
            'absent_roles': (2, 3, 4, 5, 6, 7),
            'n_present_roles': 2,
            'disc_roles': np.array([0, 1], dtype=np.int64),
            'p8': np.array(
                [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
            'unit_rows': np.array([0, 1], dtype=np.int64),
        }
        centred_vecs = {
            0: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            1: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        }
        orig_fit = mm.fit_logistic_l2
        for fail_idx in (0, 1, 2):
            call_count = {'n': 0}

            def _flaky_fit(X_in, y_in, **kwargs):
                idx = call_count['n']
                call_count['n'] += 1
                res = orig_fit(X_in, y_in, **kwargs)
                if idx == fail_idx:
                    res = dict(res, converged=False)
                return res

            with mock.patch.object(mm, 'fit_logistic_l2', side_effect=_flaky_fit):
                with self.assertRaises(SystemExit):
                    mm.fit_fold_models([dummy_sec], centred_vecs, vec_dim=4, fit_base=True)

        # 3. fit_nested_hybrid_fold fails closed (SystemExit) if train_secs contains outer_fold
        with self.assertRaises(SystemExit):
            mm.fit_nested_hybrid_fold([dummy_sec], outer_fold=0, centred_vecs=centred_vecs, vec_dim=4)

        # 4. _sigmoid emits zero RuntimeWarning for |eta| > 709 and returns finite values
        extreme_eta = np.array([-1000.0, -710.0, 0.0, 710.0, 1000.0], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            sig = mm._sigmoid(extreme_eta)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [], f'unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}')
        np.testing.assert_allclose(sig, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-15)


if __name__ == '__main__':
    unittest.main()
