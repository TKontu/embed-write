"""Tests for MV-86 Step 1: D-112 v3 Stage-1 Topical-Rival & Hybrid Placement Discovery (D-034)."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from tests.test_d112_placement_discovery import (
    MARKS_9,
    ROLES_9,
    _build_synthetic_fixture as _build_mv85_fixture,
    _sha256_file,
    _write_json,
    _write_jsonl,
)


def _build_mv86_fixture(
    root: Path,
    *,
    mv75_role_fn,
    mv82_role_fn,
    vec_fn=None,
    dim: int = 8,
    n_docs_mv75: int = 10,
    n_docs_mv82: int = 5,
    sections_per_doc_mv75: int = 2,
    sections_per_doc_mv82: int = 3,
    extra_doc_offset: float = 0.0,
    drop_unit_row: bool = False,
    duplicate_unit_row: bool = False,
    label_sentinel: str | None = None,
    run_mv85_step2: bool = True,
) -> dict:
    """Build a complete synthetic MV-86 fixture (MV-75/76/78/82/85/33 + units + BGE vectors)."""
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
    mv85_dir = fx['out_dir']
    mv86_out = root / 'mv86'
    record_path = root / 'mv86_prereg.json'
    units_path = root / 'epistemic-corpus-v3' / 'units' / 'units-sentence.jsonl'
    vectors_dir = root / 'epistemic-dims' / 'v3-vectors'
    vectors_dir.mkdir(parents=True, exist_ok=True)

    # Produce genuine MV-85 freeze.json (+ results.json when not using sentinel labels)
    pd.freeze(
        mv75_dir=fx['mv75_dir'],
        mv76_dir=fx['mv76_dir'],
        mv78_dir=fx['mv78_dir'],
        mv82_dir=fx['mv82_dir'],
        mv33_dir=fx['mv33_dir'],
        out=mv85_dir,
        record_path=None,
        expected_sha256=None,
    )
    if run_mv85_step2 and label_sentinel is None:
        pd.run(
            out=mv85_dir,
            mv75_dir=fx['mv75_dir'],
            mv76_dir=fx['mv76_dir'],
            mv78_dir=fx['mv78_dir'],
            mv82_dir=fx['mv82_dir'],
            mv33_dir=fx['mv33_dir'],
            record_path=None,
            expected_sha256=None,
            bootstrap_draws=200,
        )
    else:
        _write_json(mv85_dir / 'results.json', {'row': 'MV-85', 'placeholder': True})

    # Build units-sentence.jsonl + vectors-sentence.npy covering every sentence in mv75 & mv82
    rng = np.random.default_rng(12345)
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
                doc_shift = np.full(dim, extra_doc_offset * (d_idx + 1), dtype=np.float64)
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
                            v = np.asarray(vec_fn(split_tag, d_idx, s_ord, p_idx, k_idx, dim), dtype=np.float64)
                        else:
                            v = np.zeros(dim, dtype=np.float64)
                            v[p_idx % dim] = 1.0
                            v += rng.normal(0.0, 0.05, size=dim)
                        vecs.append((v + doc_shift).astype(np.float32))

    _add_sections(fx['mv75_dir'] / 'sections_compat.jsonl', 'mv75')
    _add_sections(fx['mv82_dir'] / 'sections_compat.jsonl', 'mv82')

    # Add 2 background sentences per doc so doc-mean differs from eligible-only mean
    for d_idx in range(n_docs_mv75):
        doc = f'doc-{d_idx:02d}'
        doc_shift = np.full(dim, extra_doc_offset * (d_idx + 1), dtype=np.float64)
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
            vecs.append((doc_shift + rng.normal(0.0, 0.1, size=dim)).astype(np.float32))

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
        'mv85_dir': mv85_dir,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'out_dir': mv86_out,
        'record_path': record_path,
    }


class TestD112PlacementRival(unittest.TestCase):
    def test_bge_centred_vs_raw_loo_parity_and_zero_norm_guard(self) -> None:
        """Doc-mean centering removes doc offset, LOO excludes s from p_home, zero-norm returns 0.0."""
        # Two orthogonal paragraph signals plus a huge shared doc offset
        doc_offset = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        p0_clean = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)
        p1_clean = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)
        # Mean of all 4 rows is [0.5, 0.5, 0, 0] + doc_offset
        X = np.vstack([p0_clean, p1_clean]) + doc_offset
        with tempfile.TemporaryDirectory() as tmp:
            npy_path = Path(tmp) / 'vectors-sentence.npy'
            np.save(npy_path, X.astype(np.float32))
            raw_map, centred_map = pr.compute_doc_centred_vectors(
                npy_path,
                doc_all_unit_rows={'doc-0': [0, 1, 2, 3]},
                needed_rows_by_doc={'doc-0': [0, 1, 2, 3]},
                expected_rows=4,
            )
        # Centred vectors should have doc mean [0.5, 0.5, 0, 0] + doc_offset removed:
        # p0 centred -> [0.5, -0.5, 0, 0], p1 centred -> [-0.5, 0.5, 0, 0]
        sum_p0_c = centred_map[0] + centred_map[1]
        sum_p1_c = centred_map[2] + centred_map[3]
        home_c = pr.score_bge_loo(centred_map[0], sum_p0_c - centred_map[0], 1)
        other_c = pr.score_bge_loo(centred_map[0], sum_p1_c, 2)
        self.assertAlmostEqual(home_c, 1.0, places=6)
        self.assertAlmostEqual(other_c, -1.0, places=6)

        # Raw vectors are dominated by doc_offset so home and other are both ~1.0
        sum_p0_r = raw_map[0] + raw_map[1]
        sum_p1_r = raw_map[2] + raw_map[3]
        home_r = pr.score_bge_loo(raw_map[0], sum_p0_r - raw_map[0], 1)
        other_r = pr.score_bge_loo(raw_map[0], sum_p1_r, 2)
        self.assertGreater(other_r, 0.99)
        self.assertGreater(home_c - other_c, home_r - other_r)

        # Zero-norm guard
        zero = np.zeros(4, dtype=np.float64)
        self.assertEqual(pr.score_bge_loo(zero, sum_p0_c, 2), 0.0)
        self.assertEqual(pr.score_bge_loo(centred_map[0], zero, 2), 0.0)
        self.assertEqual(pr.score_bge_loo(centred_map[0], sum_p0_c, 0), 0.0)

    def test_fit_hybrid_fold_grid_tiebreak_and_zero_leakage(self) -> None:
        """1-param hybrid selects w > 0 when roles clean/topic noisy, w = 0 when roles pure noise, smallest-w tiebreak."""
        rng = np.random.default_rng(42)
        n = 400
        # Case 1: topic noisy, role clean -> w_star > 0
        topic_noisy = rng.normal(0.0, 1.0, size=n)
        role_clean = np.full(n, 0.5, dtype=np.float64) + rng.normal(0.0, 0.05, size=n)
        fit1 = pr.fit_hybrid_fold(topic_noisy, role_clean)
        self.assertGreater(fit1['w_star'], 0.0)
        self.assertAlmostEqual(fit1['sigma_topic'], float(np.std(topic_noisy, ddof=0)), places=12)
        self.assertAlmostEqual(fit1['sigma_role'], float(np.std(role_clean, ddof=0)), places=12)
        self.assertGreater(fit1['train_pair_acc'], 0.95)

        # Case 2: topic clean, role pure noise -> w_star == 0.0 (or smallest winning w)
        topic_clean = np.full(n, 1.0, dtype=np.float64) + rng.normal(0.0, 0.05, size=n)
        role_noise = rng.normal(-0.2, 1.0, size=n)
        fit2 = pr.fit_hybrid_fold(topic_clean, role_noise)
        self.assertEqual(fit2['w_star'], 0.0)

        # Case 3: exact tie across all w (both always positive) -> smallest w (0.0)
        fit_tie = pr.fit_hybrid_fold(np.ones(50), np.ones(50))
        self.assertEqual(fit_tie['w_star'], 0.0)
        self.assertEqual(fit_tie['sigma_topic'], 1.0)
        self.assertEqual(fit_tie['sigma_role'], 1.0)
        self.assertAlmostEqual(fit_tie['train_pair_acc'], 1.0, places=12)

        # Case 4: zero fold leakage — perturbing held-out fold k does not alter fold_params[k]
        def _role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % 3]

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            def _vec_clean(_sp: str, _d: int, _s: int, p: int, _k: int, dim: int) -> np.ndarray:
                v = np.zeros(dim, dtype=np.float64)
                v[p % dim] = 1.0
                return v

            def _vec_perturbed(_sp: str, d: int, _s: int, p: int, _k: int, dim: int) -> np.ndarray:
                v = np.zeros(dim, dtype=np.float64)
                if d % 5 == 0:
                    v[(p + 4) % dim] = -5.0  # drastically perturb fold 0 only
                else:
                    v[p % dim] = 1.0
                return v

            fx1 = _build_mv86_fixture(
                Path(tmp1), mv75_role_fn=_role, mv82_role_fn=_role, vec_fn=_vec_clean, run_mv85_step2=True,
            )
            fx2 = _build_mv86_fixture(
                Path(tmp2), mv75_role_fn=_role, mv82_role_fn=_role, vec_fn=_vec_perturbed, run_mv85_step2=True,
            )
            for fx in (fx1, fx2):
                pr.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv85_dir=fx['mv85_dir'], units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )
            r1 = pr.run(
                out=fx1['out_dir'], mv75_dir=fx1['mv75_dir'], mv76_dir=fx1['mv76_dir'],
                mv78_dir=fx1['mv78_dir'], mv82_dir=fx1['mv82_dir'], mv85_dir=fx1['mv85_dir'],
                units_path=fx1['units_path'], vectors_dir=fx1['vectors_dir'], mv33_dir=fx1['mv33_dir'],
                record_path=fx1['record_path'], expected_sha256=None, bootstrap_draws=50,
            )
            r2 = pr.run(
                out=fx2['out_dir'], mv75_dir=fx2['mv75_dir'], mv76_dir=fx2['mv76_dir'],
                mv78_dir=fx2['mv78_dir'], mv82_dir=fx2['mv82_dir'], mv85_dir=fx2['mv85_dir'],
                units_path=fx2['units_path'], vectors_dir=fx2['vectors_dir'], mv33_dir=fx2['mv33_dir'],
                record_path=fx2['record_path'], expected_sha256=None, bootstrap_draws=50,
            )
            self.assertEqual(
                r1['mv75_teacher']['oof_fold_params']['0'],
                r2['mv75_teacher']['oof_fold_params']['0'],
            )

    def test_synthetic_end_to_end_run_parity_bootstrap_and_complementarity(self) -> None:
        """End-to-end synthetic freeze -> verify_freeze -> run checks role_loo parity, hybrids, CIs, complementarity."""
        rng = np.random.default_rng(77)

        def _role(_d: int, _s: int, p: int, k: int) -> str:
            # Strong paragraph role signal with 1 noisy sentence per paragraph
            if k == 0:
                return ROLES_9[(p + 1) % 3]
            return ROLES_9[p % 3]

        def _vec(_split: str, _d: int, _s: int, p: int, k: int, dim: int) -> np.ndarray:
            # Strong paragraph topic signal, orthogonal to role noise on k == 1
            v = np.zeros(dim, dtype=np.float64)
            if k == 1:
                v[(p + 2) % dim] = 1.0
            else:
                v[p % dim] = 1.0
            return v + rng.normal(0.0, 0.05, size=dim)

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_mv86_fixture(
                Path(tmp),
                mv75_role_fn=_role,
                mv82_role_fn=_role,
                vec_fn=_vec,
                extra_doc_offset=5.0,
                run_mv85_step2=True,
            )
            frz = pr.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv85_dir=fx['mv85_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                out=fx['out_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )
            self.assertEqual(frz['files'], ['freeze.json'])
            vf = pr.verify_freeze(
                out=fx['out_dir'],
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv85_dir=fx['mv85_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )
            self.assertTrue(vf['ok'])

            res = pr.run(
                out=fx['out_dir'],
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv85_dir=fx['mv85_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
                bootstrap_draws=200,
            )
            # Role LOO parity with MV-85 results.json <= 1e-12
            self.assertTrue(res['mv85_role_loo_parity']['passed'])
            self.assertLessEqual(res['mv85_role_loo_parity']['max_abs_diff'], 1e-12)
            self.assertGreaterEqual(res['mv85_role_loo_parity']['n_checked'], 24)

            # All 5 scorers and all 5 paired diffs present on teacher and student arms
            for block in (
                res['mv75_teacher'],
                res['mv78_teacher'],
                res['mv78_student']['all_student_eligible']['mv76_soft'],
                res['mv78_student']['all_student_eligible']['mv76_hard'],
                res['mv78_student']['teacher_eligible']['mv76_soft'],
                res['mv75_student_oof_diagnostic']['all_student_eligible']['mv76_soft'],
            ):
                hr = block['home_ranking']
                for sc in ('role_loo', 'bge_centred_loo', 'bge_raw_loo', 'hybrid_oof', 'hybrid_fixed_020'):
                    self.assertIn(sc, hr)
                    self.assertIsNotNone(hr[sc]['home_pair_acc']['figure'])
                    self.assertIsNotNone(hr[sc]['home_top1_acc']['figure'])
                for diff_key in (
                    'topic_minus_role',
                    'hybrid_minus_topic',
                    'hybrid_fixed_minus_topic',
                    'hybrid_minus_role',
                    'centred_minus_raw',
                ):
                    self.assertIn(diff_key, hr['paired_diffs'])
                    self.assertIsNotNone(hr['paired_diffs'][diff_key]['ci_lo'])
                comp = block['complementarity']
                for k in ('pearson_r', 'spearman_rho', 'role_on_topic_errors', 'topic_on_role_errors'):
                    self.assertIn(k, comp)
                ctg = comp['contingency']
                self.assertEqual(
                    ctg['both_right']
                    + ctg['only_topic_right']
                    + ctg['only_role_right']
                    + ctg['both_wrong']
                    + ctg['either_tie'],
                    ctg['total_pairs'],
                )

            # Verdicts structure
            self.assertIn(
                res['verdicts']['topic_vs_role_verdict'],
                ('topic_beats_role', 'role_beats_topic', 'comparable_or_mixed'),
            )
            self.assertIn(
                res['verdicts']['hybrid_vs_topic_verdict'],
                ('roles_add_beyond_topic', 'roles_hurt_topic', 'roles_redundant_or_marginal_vs_topic'),
            )
            self.assertIn(
                res['verdicts']['student_hybrid_transfer_verdict'],
                (
                    'student_hybrid_beats_topic_externally',
                    'student_hybrid_hurts_topic_externally',
                    'student_hybrid_neutral_or_mixed_externally',
                ),
            )

    def test_evaluate_verdicts_exhaustive_reachability(self) -> None:
        """All 3 verdict axes cover all 3 outcomes exhaustively and handle None safely."""
        # Axis 1: topic_vs_role_verdict
        v_topic = pr.evaluate_verdicts(
            mv75_topic_minus_role_ci_lo=0.05,
            mv75_topic_minus_role_ci_hi=0.12,
            mv78_topic_minus_role_delta=0.04,
            mv75_hybrid_minus_topic_ci_lo=0.01,
            mv75_hybrid_minus_topic_ci_hi=0.05,
            mv78_hybrid_minus_topic_delta=0.02,
            mv78_student_hybrid_minus_topic_ci_lo=0.01,
            mv78_student_hybrid_minus_topic_ci_hi=0.04,
        )
        self.assertEqual(v_topic['topic_vs_role_verdict'], 'topic_beats_role')
        self.assertEqual(v_topic['hybrid_vs_topic_verdict'], 'roles_add_beyond_topic')
        self.assertEqual(v_topic['student_hybrid_transfer_verdict'], 'student_hybrid_beats_topic_externally')

        v_role = pr.evaluate_verdicts(
            mv75_topic_minus_role_ci_lo=-0.12,
            mv75_topic_minus_role_ci_hi=-0.02,
            mv78_topic_minus_role_delta=-0.03,
            mv75_hybrid_minus_topic_ci_lo=-0.05,
            mv75_hybrid_minus_topic_ci_hi=-0.01,
            mv78_hybrid_minus_topic_delta=-0.02,
            mv78_student_hybrid_minus_topic_ci_lo=-0.05,
            mv78_student_hybrid_minus_topic_ci_hi=-0.01,
        )
        self.assertEqual(v_role['topic_vs_role_verdict'], 'role_beats_topic')
        self.assertEqual(v_role['hybrid_vs_topic_verdict'], 'roles_hurt_topic')
        self.assertEqual(v_role['student_hybrid_transfer_verdict'], 'student_hybrid_hurts_topic_externally')

        v_mixed = pr.evaluate_verdicts(
            mv75_topic_minus_role_ci_lo=-0.02,
            mv75_topic_minus_role_ci_hi=0.04,
            mv78_topic_minus_role_delta=0.01,
            mv75_hybrid_minus_topic_ci_lo=-0.01,
            mv75_hybrid_minus_topic_ci_hi=0.02,
            mv78_hybrid_minus_topic_delta=0.005,
            mv78_student_hybrid_minus_topic_ci_lo=-0.01,
            mv78_student_hybrid_minus_topic_ci_hi=0.02,
        )
        self.assertEqual(v_mixed['topic_vs_role_verdict'], 'comparable_or_mixed')
        self.assertEqual(v_mixed['hybrid_vs_topic_verdict'], 'roles_redundant_or_marginal_vs_topic')
        self.assertEqual(v_mixed['student_hybrid_transfer_verdict'], 'student_hybrid_neutral_or_mixed_externally')

        # None/NaN safety
        v_none = pr.evaluate_verdicts(
            mv75_topic_minus_role_ci_lo=None,
            mv75_topic_minus_role_ci_hi=float('nan'),
            mv78_topic_minus_role_delta=None,
            mv75_hybrid_minus_topic_ci_lo=None,
            mv75_hybrid_minus_topic_ci_hi=None,
            mv78_hybrid_minus_topic_delta=None,
            mv78_student_hybrid_minus_topic_ci_lo=None,
            mv78_student_hybrid_minus_topic_ci_hi=None,
        )
        self.assertEqual(v_none['topic_vs_role_verdict'], 'comparable_or_mixed')
        self.assertEqual(v_none['hybrid_vs_topic_verdict'], 'roles_redundant_or_marginal_vs_topic')
        self.assertEqual(v_none['student_hybrid_transfer_verdict'], 'student_hybrid_neutral_or_mixed_externally')

    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        """freeze() and verify_freeze() never call np.load, never inspect labels, and write strictly 1 file."""
        sentinel = 'SENTINEL_UNTOUCHED_RIVAL_LABEL_999'

        def _role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % len(ROLES_9)]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_mv86_fixture(
                Path(tmp),
                mv75_role_fn=_role,
                mv82_role_fn=_role,
                label_sentinel=sentinel,
                run_mv85_step2=False,
            )
            with mock.patch('numpy.load', side_effect=AssertionError('np.load MUST NOT be called in Step 1')):
                res = pr.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv85_dir=fx['mv85_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=fx['out_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
                vf = pr.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv85_dir=fx['mv85_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )

            self.assertEqual(res['files'], ['freeze.json'])
            self.assertTrue(vf['ok'])
            frz_text = (fx['out_dir'] / 'freeze.json').read_text(encoding='utf-8')
            rec_text = fx['record_path'].read_text(encoding='utf-8')
            self.assertNotIn(sentinel, frz_text)
            self.assertNotIn(sentinel, rec_text)

            frz_obj = json.loads(frz_text)
            self.assertIs(frz_obj['step2_run'], False)
            self.assertIs(frz_obj['predictions_npz_loaded'], False)
            self.assertIs(frz_obj['vectors_npy_loaded'], False)
            self.assertIs(frz_obj['labels_inspected'], False)
            self.assertEqual(frz_obj['cloud_spend_usd'], 0.0)

    def test_fail_closed_tamper_detection_and_bijection_checks(self) -> None:
        """Fail-closed detection for mutated upstream, mutated freeze, extra file, broken bijection, and role_loo mismatch."""
        def _role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % len(ROLES_9)]

        # 1. Missing unit row -> bijection failure
        with tempfile.TemporaryDirectory() as tmp:
            fx_miss = _build_mv86_fixture(
                Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role, drop_unit_row=True, run_mv85_step2=False,
            )
            with self.assertRaises(SystemExit):
                pr.verify_inputs(
                    mv75_dir=fx_miss['mv75_dir'],
                    mv76_dir=fx_miss['mv76_dir'],
                    mv78_dir=fx_miss['mv78_dir'],
                    mv82_dir=fx_miss['mv82_dir'],
                    mv85_dir=fx_miss['mv85_dir'],
                    units_path=fx_miss['units_path'],
                    vectors_dir=fx_miss['vectors_dir'],
                    mv33_dir=fx_miss['mv33_dir'],
                    expected_sha256=None,
                )

        # 2. Duplicate unit row -> bijection failure
        with tempfile.TemporaryDirectory() as tmp:
            fx_dup = _build_mv86_fixture(
                Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role, duplicate_unit_row=True, run_mv85_step2=False,
            )
            with self.assertRaises(SystemExit):
                pr.verify_inputs(
                    mv75_dir=fx_dup['mv75_dir'],
                    mv76_dir=fx_dup['mv76_dir'],
                    mv78_dir=fx_dup['mv78_dir'],
                    mv82_dir=fx_dup['mv82_dir'],
                    mv85_dir=fx_dup['mv85_dir'],
                    units_path=fx_dup['units_path'],
                    vectors_dir=fx_dup['vectors_dir'],
                    mv33_dir=fx_dup['mv33_dir'],
                    expected_sha256=None,
                )

        # 3. Extra file, mutated freeze.json, mutated upstream hash, and MV-85 role_loo parity mismatch
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_mv86_fixture(
                Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role, run_mv85_step2=True,
            )
            pr.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv85_dir=fx['mv85_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                out=fx['out_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )
            # Extra file in out_dir fails verify_freeze
            stray = fx['out_dir'] / 'stray.txt'
            stray.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                pr.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv85_dir=fx['mv85_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
            stray.unlink()

            # Mutated freeze.json fails verify_freeze (record mismatch)
            frz_path = fx['out_dir'] / 'freeze.json'
            orig_frz = frz_path.read_text(encoding='utf-8')
            frz_path.write_text(orig_frz + ' ', encoding='utf-8')
            with self.assertRaises(SystemExit):
                pr.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv85_dir=fx['mv85_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
            frz_path.write_text(orig_frz, encoding='utf-8')

            # Mutated upstream mv85/results.json fails verify_freeze
            mv85_res_path = fx['mv85_dir'] / 'results.json'
            mv85_res = json.loads(mv85_res_path.read_text(encoding='utf-8'))
            mv85_res['mv75_teacher']['home_ranking']['role_loo']['home_pair_acc']['figure'] += 1e-6
            _write_json(mv85_res_path, mv85_res)
            with self.assertRaises(SystemExit):
                pr.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv85_dir=fx['mv85_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )

            # Re-freeze with the tampered mv85/results.json -> run() must fail closed on role_loo parity!
            frz_path.unlink()
            pr.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv85_dir=fx['mv85_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                mv33_dir=fx['mv33_dir'],
                out=fx['out_dir'],
                record_path=fx['record_path'],
                expected_sha256=None,
            )
            with self.assertRaises(SystemExit):
                pr.run(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv85_dir=fx['mv85_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                    bootstrap_draws=200,
                )


if __name__ == '__main__':
    unittest.main()
