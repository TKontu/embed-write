"""Tests for MV-153 (D-187): Stage-1 D-161 Missing-Move Operational Check on Discovery 5-fold CV
and Public OOD-01.

Strictly synthetic in-memory/tempdir fixtures ONLY: zero reads of real corpus, private outputs,
or network sockets (LLAMASWAP_URL blocked).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d171_mv141_prod_ood_check as mv141
from experiments import d187_mv153_d161_missing_move as mv153
from experiments import move_tagger_multi as mtm

ROLE_CLASSES = list(mv122.ROLE_CLASSES)
SUBSTANTIVE_ROLES = ROLE_CLASSES[:8]
MARKS = list(mv141.MARKS)
N_ROLES = len(ROLE_CLASSES)
N_MARKS = len(MARKS)
BGE_DIM = 12


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


def _make_role_cell(a: str | None, b: str | None) -> dict:
    if a is not None and b is not None:
        if a == b:
            return {'A': a, 'B': b, 'soft': {a: 1.0}}
        return {'A': a, 'B': b, 'soft': {a: 0.5, b: 0.5}}
    return {'A': a, 'B': b, 'soft': None}


def _make_mark_cells(flags: dict[str, bool]) -> dict[str, dict]:
    return {m: {'A': bool(flags.get(m, False)), 'B': bool(flags.get(m, False))} for m in MARKS}


def _make_synthetic_split(
    prefix: str,
    n_docs: int,
    *,
    with_folds: bool,
    seed: int,
    n_secs_per_doc: int = 2,
) -> tuple[list[dict], list[dict], np.ndarray, dict[str, np.ndarray], np.ndarray, list[str]]:
    """Build synthetic sections, table rows, role probs, mark probs, BGE vectors, and sent_ids.

    Creates two clean co-occurrence archetypes so roles (0,1,2,3) co-occur in archetype A and
    roles (4,5,6,7) co-occur in archetype B, plus an 'other' sentence in every section.
    """
    rng = np.random.default_rng(seed)
    sections: list[dict] = []
    table_rows: list[dict] = []
    role_probs_list: list[np.ndarray] = []
    mark_probs_dict: dict[str, list[np.ndarray]] = {m: [] for m in MARKS}
    bge_list: list[np.ndarray] = []
    sent_ids: list[str] = []

    archetypes = [
        [0, 1, 2, 3, 8],
        [4, 5, 6, 7, 8],
        [0, 2, 4, 8],
    ]

    for d_idx in range(n_docs):
        doc_id = f'{prefix}_doc_{d_idx:02d}'
        fold = (d_idx % 5) if with_folds else None
        doc_shift = rng.normal(0.0, 1.0, size=BGE_DIM)
        for s_idx in range(n_secs_per_doc):
            sec_id = f'sec_{s_idx}'
            arch = archetypes[(d_idx + s_idx) % len(archetypes)]
            # 2 paragraphs: first has 3 sents, second has len(arch) - 3 sents (at least 1)
            n_s = len(arch)
            p0_len = 3
            p1_len = n_s - p0_len
            paragraphs = [
                {'frame': [f'Synth {doc_id} {sec_id} p0 s{j}.' for j in range(p0_len)]},
                {'frame': [f'Synth {doc_id} {sec_id} p1 s{j}.' for j in range(p1_len)]},
            ]
            proto = np.zeros(BGE_DIM, dtype=np.float32)
            base_slot = ((d_idx + s_idx) % len(archetypes)) * 4
            proto[base_slot : base_slot + 4] = 1.0

            for sent_cursor, r_idx in enumerate(arch):
                p_idx = 0 if sent_cursor < p0_len else 1
                in_p_idx = sent_cursor if p_idx == 0 else (sent_cursor - p0_len)
                role_name = ROLE_CLASSES[r_idx]
                # Make one sentence teacher-disagreed to verify teacher_eligible vs all_student_eligible
                if d_idx == 0 and s_idx == 0 and sent_cursor == 0:
                    cell = _make_role_cell(ROLE_CLASSES[0], ROLE_CLASSES[1])
                else:
                    cell = _make_role_cell(role_name, role_name)

                mark_flags = {m: ((m_i % 2 == 0) == ((d_idx + s_idx) % 2 == 0)) for m_i, m in enumerate(MARKS)}
                row = {
                    'doc': doc_id,
                    'section': sec_id,
                    'sentence': sent_cursor,
                    'fold': fold,
                    'use': 'main',
                    'counts': with_folds,
                    'role': cell,
                    'marks': _make_mark_cells(mark_flags),
                }
                if not with_folds:
                    row['training'] = 'never'
                table_rows.append(row)

                p_vec = np.full(N_ROLES, 0.04 / (N_ROLES - 1), dtype=np.float32)
                p_vec[r_idx] = 0.96
                role_probs_list.append(p_vec)

                for m_name in MARKS:
                    p_yes = 0.90 if mark_flags[m_name] else 0.10
                    mark_probs_dict[m_name].append(np.array([1.0 - p_yes, p_yes], dtype=np.float32))

                v = proto + 0.15 * rng.normal(0.0, 1.0, size=BGE_DIM) + doc_shift
                bge_list.append(v.astype(np.float32))
                sent_ids.append(f'{doc_id}::{sec_id}::p{p_idx}::s{in_p_idx}')

            sections.append({'doc': doc_id, 'section': sec_id, 'paragraphs': paragraphs})

    role_probs = np.stack(role_probs_list, axis=0)
    mark_probs = {m: np.stack(vs, axis=0) for m, vs in mark_probs_dict.items()}
    bge_vecs = np.stack(bge_list, axis=0)
    return sections, table_rows, role_probs, mark_probs, bge_vecs, sent_ids


def _build_synthetic_workspace(
    root: Path,
    *,
    overlap_test_half: bool = False,
    overlap_mv33: bool = False,
    overlap_disc_pub: bool = False,
    overlap_pub_disc33: bool = False,
    n_disc_docs: int = 5,
    n_pub_docs: int = 4,
    n_secs_per_doc: int = 2,
) -> mv153.At:
    disc_secs, disc_rows, disc_r_probs, disc_m_probs, disc_bge, _ = _make_synthetic_split(
        'disc', n_disc_docs, with_folds=True, seed=15301, n_secs_per_doc=n_secs_per_doc,
    )
    pub_secs, pub_rows, pub_r_probs, pub_m_probs, pub_bge, pub_sids = _make_synthetic_split(
        'pub', n_pub_docs, with_folds=False, seed=15302, n_secs_per_doc=n_secs_per_doc,
    )

    if overlap_disc_pub:
        old_doc = pub_secs[0]['doc']
        new_doc = disc_secs[0]['doc']
        for s in pub_secs:
            if s['doc'] == old_doc:
                s['doc'] = new_doc
        for r in pub_rows:
            if r['doc'] == old_doc:
                r['doc'] = new_doc
        pub_sids = [
            (new_doc + sid[len(old_doc):]) if sid.startswith(old_doc + '::') else sid
            for sid in pub_sids
        ]

    mv134_dir = root / 'mv134'
    mv135_dir = root / 'mv135'
    mv141_dir = root / 'mv141'
    mv142_dir = root / 'mv142'
    mv84_dir = root / 'mv84'
    mv92_dir = root / 'mv92'
    ood_dir = root / 'ood'
    ood_rd04_dir = root / 'ood_rd04'
    mv40_freeze = root / 'mv40' / 'freeze.json'
    mv33_freeze = root / 'mv33' / 'freeze.json'
    out_dir = root / 'out_mv153'

    _write_jsonl(mv134_dir / 'table-discovery.jsonl', disc_rows)
    _write_jsonl(mv134_dir / 'table-public.jsonl', pub_rows)
    _write_jsonl(mv84_dir / 'sections_compat.jsonl', disc_secs)
    _write_jsonl(mv84_dir / 'table_compat.jsonl', disc_rows)
    _write_json(mv84_dir / 'plan.json', {
        'folds': 5,
        'roles': ROLE_CLASSES,
    })
    _write_jsonl(ood_dir / 'sections.jsonl', pub_secs)

    # MV-135 OOF predictions.npz (2 seeds)
    mv135_score_dir = mv135_dir / 'score'
    mv135_score_dir.mkdir(parents=True, exist_ok=True)
    npz135_dict: dict[str, np.ndarray] = {
        'private__role': np.stack([disc_r_probs, disc_r_probs], axis=0).astype(np.float64),
    }
    for m in MARKS:
        npz135_dict[f'private__{m}'] = np.stack([disc_m_probs[m], disc_m_probs[m]], axis=0).astype(np.float64)
    np.savez(mv135_score_dir / 'predictions.npz', **npz135_dict)
    _write_json(mv135_dir / 'freeze.json', {'row': 'MV-135', 'ok': True})
    _write_json(mv135_dir / 'results.json', {'row': 'MV-135', 'ok': True})

    pub_keys_sha = mtm._sha256_obj([[r['doc'], r['section'], r['sentence']] for r in pub_rows])
    _write_json(mv135_score_dir / 'score.json', {
        'predictions_sha256': mtm._sha256_file(mv135_score_dir / 'predictions.npz'),
        'labels': {
            'sha256': {
                'table-discovery.jsonl': mtm._sha256_file(mv134_dir / 'table-discovery.jsonl'),
                'table-public.jsonl': mtm._sha256_file(mv134_dir / 'table-public.jsonl'),
            },
        },
        'private_sentences': len(disc_rows),
        'public_sentences': len(pub_rows),
        'public_keys_sha256': pub_keys_sha,
    })

    # MV-141 public predictions.npz
    mv141_dir.mkdir(parents=True, exist_ok=True)
    npz141_dict: dict[str, np.ndarray] = {'role': pub_r_probs.astype(np.float32)}
    for m in MARKS:
        npz141_dict[m] = pub_m_probs[m].astype(np.float32)
    np.savez(mv141_dir / 'predictions.npz', **npz141_dict)
    _write_json(mv141_dir / 'freeze.json', {'row': 'MV-141', 'ok': True})
    _write_json(mv141_dir / 'results.json', {'row': 'MV-141', 'ok': True})
    _write_json(mv141_dir / 'score_meta.json', {
        'predictions_sha256': mtm._sha256_file(mv141_dir / 'predictions.npz'),
        'public_keys_sha256': pub_keys_sha,
        'n_sentences': len(pub_rows),
        'n_documents': len({r['doc'] for r in pub_rows}),
    })

    # MV-142 freeze.json
    _write_json(mv142_dir / 'freeze.json', {'row': 'MV-142', 'step2_run': False})

    # MV-92 discovery BGE vectors
    mv92_dir.mkdir(parents=True, exist_ok=True)
    np.savez(mv92_dir / 'vectors.npz', bge_m3_indep=disc_bge.astype(np.float32))
    _write_json(mv92_dir / 'freeze.json', {
        'upstream_sha256': {
            'mv84': {'table_compat.jsonl': mtm._sha256_file(mv84_dir / 'table_compat.jsonl')},
        },
    })

    # OOD RD04 BGE vectors
    ood_rd04_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        ood_rd04_dir / 'ood_bge_vectors.npz',
        vectors=pub_bge.astype(np.float32),
        sent_ids=np.asarray(pub_sids, dtype='<U64'),
    )

    # Isolation files (mv40/freeze.json & mv33/freeze.json)
    test_docs = ['locked_test_00', 'locked_test_01']
    if overlap_test_half:
        test_docs[0] = disc_secs[0]['doc']
    disc33_docs = sorted({r['doc'] for r in disc_rows}) + ['extra_disc33_00']
    if overlap_pub_disc33:
        disc33_docs.append(pub_secs[0]['doc'])
    _write_json(mv40_freeze, {
        'discovery': {'order': [{'section': [d, 's0']} for d in disc33_docs]},
        'test': {'order': [{'section': [d, 's0']} for d in test_docs]},
    })

    mv33_docs = ['mv33_doc_00', 'mv33_doc_01']
    if overlap_mv33:
        mv33_docs[0] = pub_secs[0]['doc']
    _write_json(mv33_freeze, {'sections': [{'key': [d, 's0']} for d in mv33_docs]})

    return mv153.At(
        out=out_dir,
        mv142_freeze=mv142_dir / 'freeze.json',
        mv134_dir=mv134_dir,
        mv135_dir=mv135_dir,
        mv141_dir=mv141_dir,
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        ood_dir=ood_dir,
        ood_rd04_dir=ood_rd04_dir,
        mv40_freeze=mv40_freeze,
        mv33_freeze=mv33_freeze,
        expected_sha256=None,
        bge_dim=BGE_DIM,
    )


class TestMV153MissingMove(unittest.TestCase):
    def setUp(self) -> None:
        self._sock_patch = mock.patch.object(
            socket.socket, 'connect', side_effect=AssertionError('network access forbidden in MV-153 tests'),
        )
        self._sock_patch.start()
        self.addCleanup(self._sock_patch.stop)

    def test_upstream_schema_alignment_no_bogus_keys(self) -> None:
        self.assertEqual(mv153.ROLE_CLASSES, tuple(mv122.ROLE_CLASSES))
        self.assertEqual(len(mv153.SUBSTANTIVE_ROLES), 8)
        self.assertNotIn('other', mv153.SUBSTANTIVE_ROLES)
        self.assertEqual(mv153.ROLE_CLASSES[8], 'other')
        self.assertEqual(mv153.MARKS, tuple(mv141.MARKS))
        self.assertEqual(len(mv153.MARKS), 8)
        self.assertIn('states_own_conclusion', mv153.MARKS)
        self.assertNotIn('epistemic_certainty', mv153.MARKS)

    def test_single_role_deletion_and_negative_controls(self) -> None:
        # Build one section with 3 substantive roles (0, 1, 2) + 'other' (8)
        recs = []
        for idx, r_idx in enumerate([0, 0, 1, 2, 8]):
            p9 = np.full(N_ROLES, 0.01, dtype=np.float64)
            p9[r_idx] = 0.92
            bge = np.zeros(BGE_DIM, dtype=np.float64)
            bge[idx % BGE_DIM] = 1.0
            recs.append({
                'doc': 'd0',
                'section': 's0',
                'sentence': idx,
                'fold': 0,
                'disc_role': r_idx,
                'role_vec': p9,
                'mark_vec': np.full(N_MARKS, 0.25 * (idx + 1) / 5.0, dtype=np.float64),
                'bge_centered': bge,
            })
        secs = mv153.build_section_records(recs)
        self.assertEqual(len(secs), 1)
        sec = secs[0]
        self.assertEqual(sec['present_roles'], (0, 1, 2))
        self.assertEqual(sec['absent_roles'], (3, 4, 5, 6, 7))
        self.assertEqual(sec['n_sents'], 5)

        # Positive deletion of role 0 leaves 3 sentences (roles 1, 2, 8)
        sub_pos = mv153._subset_without_role(sec, 0)
        self.assertEqual(sub_pos['n_sents'], 3)
        feat_len = mv153.extract_features(sub_pos, 0, 'length_base_rate')
        self.assertEqual(feat_len.shape, (2,))
        self.assertAlmostEqual(feat_len[0], math.log1p(3.0), places=12)
        self.assertAlmostEqual(feat_len[1], 3.0, places=12)

        feat_cooc = mv153.extract_features(sub_pos, 0, 'd161_move_cooc')
        # 2 length + 8 other-role counts (roles 1..8) + 8 other-role rates = 18
        self.assertEqual(feat_cooc.shape, (18,))
        feat_marks = mv153.extract_features(sub_pos, 0, 'd161_move_plus_marks')
        self.assertEqual(feat_marks.shape, (26,))
        feat_bge = mv153.extract_features(sub_pos, 0, 'bge_topic')
        self.assertEqual(feat_bge.shape, (2 + BGE_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(feat_bge[2:])), 1.0, places=12)

        # Negative control on absent role 3 uses all 5 unperturbed sentences
        feat_neg_len = mv153.extract_features(sec, 3, 'length_base_rate')
        self.assertAlmostEqual(feat_neg_len[1], 5.0, places=12)

    def test_logistic_primal_and_woodbury_dual_equivalence(self) -> None:
        rng = np.random.default_rng(15399)
        X = rng.normal(0.0, 1.0, size=(40, 80))
        y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.3, size=40) > 0.0).astype(np.float64)
        lam = np.full(80, 10.0, dtype=np.float64)
        lam[:2] = 1.0

        m_primal = mv153.fit_logistic_l2(X, y, lam=lam, solver='primal')
        m_dual = mv153.fit_logistic_l2(X, y, lam=lam, solver='woodbury')
        self.assertTrue(m_primal['converged'])
        self.assertTrue(m_dual['converged'])
        self.assertLessEqual(m_primal['grad_norm'], 1e-12)
        self.assertLessEqual(m_dual['grad_norm'], 1e-12)
        self.assertAlmostEqual(m_primal['b'], m_dual['b'], places=10)
        np.testing.assert_allclose(m_primal['w'], m_dual['w'], atol=1e-10)

    def test_tau_oof_calibration_primary_and_fallback(self) -> None:
        # Case 1: clears P_op >= 0.70 and FF_clean/doc <= 1.0
        # At tau=0.85: TP=3, FP=0, P=1.00, R=0.75, FF/doc=0.00
        # At tau=0.40: TP=4, FP=2, P=4/6=0.667 < 0.70 (rejected)
        scores = np.array([0.95, 0.90, 0.85, 0.80, 0.50, 0.40, 0.20, 0.10], dtype=np.float64)
        y = np.array([1, 1, 1, 0, 0, 1, 0, 0], dtype=np.int8)
        cal = mv153.calibrate_tau_oof(scores, y, n_docs=2)
        self.assertEqual(cal['selection_mode'], 'primary_clears_p70_ff1')
        self.assertAlmostEqual(cal['tau_oof'], 0.85, places=12)
        self.assertGreaterEqual(cal['oof_precision'], 0.70)
        self.assertLessEqual(cal['oof_ff_per_doc'], 1.0)
        self.assertAlmostEqual(cal['oof_recall'], 0.75, places=12)

        # Case 2: fallback when no threshold clears P_op >= 0.70
        scores_fb = np.array([0.90, 0.85, 0.80, 0.20, 0.10], dtype=np.float64)
        y_fb = np.array([0, 1, 0, 1, 0], dtype=np.int8)
        cal_fb = mv153.calibrate_tau_oof(scores_fb, y_fb, n_docs=2)
        self.assertEqual(cal_fb['selection_mode'], 'fallback_max_p_under_ff1')
        self.assertLessEqual(cal_fb['oof_ff_per_doc'], 1.0)
        self.assertAlmostEqual(cal_fb['oof_precision'], 0.50, places=12)

    def test_verdict_boundaries_both_axes(self) -> None:
        # Axis 1: clears_g05_missing_move_bar
        v1 = mv153.evaluate_verdicts(
            op_arms_pub={
                'd161_move_cooc': {'precision': 0.65, 'recall': 0.55, 'ff_clean_per_doc': 0.8},
                'd161_move_plus_marks': {'precision': 0.70, 'recall': 0.50, 'ff_clean_per_doc': 1.0},
                'hybrid_oof': {'precision': 0.60, 'recall': 0.40, 'ff_clean_per_doc': 1.2},
            },
            delta_hybrid_vs_topic={'figure': 0.02, 'ci_lo': 0.0001},
            delta_moves_marks_vs_topic={'figure': 0.01, 'ci_lo': -0.01},
        )
        self.assertEqual(v1['missing_move_g05_operational_verdict'], 'clears_g05_missing_move_bar')
        self.assertEqual(v1['missing_move_beyond_topic_verdict'], 'd161_moves_add_beyond_topic')

        # Axis 1: partial_operational_signal_below_g05 (R_op in [0.25, 0.50))
        v2 = mv153.evaluate_verdicts(
            op_arms_pub={
                'd161_move_cooc': {'precision': 0.72, 'recall': 0.499, 'ff_clean_per_doc': 1.0},
                'd161_move_plus_marks': {'precision': 0.69, 'recall': 0.60, 'ff_clean_per_doc': 0.5},
                'hybrid_oof': {'precision': 0.75, 'recall': 0.25, 'ff_clean_per_doc': 0.9},
            },
            delta_hybrid_vs_topic={'figure': 0.0199, 'ci_lo': 0.005},
            delta_moves_marks_vs_topic={'figure': 0.03, 'ci_lo': 0.0},  # ci_lo must be > 0.0
        )
        self.assertEqual(v2['missing_move_g05_operational_verdict'], 'partial_operational_signal_below_g05')
        self.assertEqual(v2['missing_move_beyond_topic_verdict'], 'd161_moves_marginal_or_redundant_vs_topic')

        # Axis 1: insufficient (FF_clean/doc > 1.0 or R_op < 0.25 or None/NaN)
        v3 = mv153.evaluate_verdicts(
            op_arms_pub={
                'd161_move_cooc': {'precision': 0.80, 'recall': 0.60, 'ff_clean_per_doc': 1.01},
                'd161_move_plus_marks': {'precision': 0.80, 'recall': 0.249, 'ff_clean_per_doc': 0.5},
                'hybrid_oof': {'precision': None, 'recall': 0.0, 'ff_clean_per_doc': 0.0},
            },
            delta_hybrid_vs_topic={'figure': None, 'ci_lo': None},
            delta_moves_marks_vs_topic={'figure': 0.02, 'ci_lo': 0.001},
        )
        self.assertEqual(v3['missing_move_g05_operational_verdict'], 'missing_move_insufficient_for_g05')
        self.assertEqual(v3['missing_move_beyond_topic_verdict'], 'd161_moves_add_beyond_topic')

    def test_freeze_verify_mutation_extra_file_and_blindness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1!')):
                frz_res = mv153.freeze(at)
                self.assertTrue(frz_res['ok'])
                self.assertEqual(frz_res['files'], ['freeze.json'])
                self.assertFalse(frz_res['step2_run'])
                self.assertEqual(frz_res['gpu_fits_run'], 0)
                self.assertEqual(frz_res['llm_calls_made'], 0)
                self.assertFalse(frz_res['real_scores_read'])
                self.assertEqual(frz_res['structural_counts']['discovery']['discovery_table_oob'], 0)
                self.assertEqual(frz_res['structural_counts']['public_ood']['public_table_oob'], 0)

                vf = mv153.verify_freeze(at)
                self.assertTrue(vf['ok'])
                self.assertEqual(vf['files'], ['freeze.json'])

            # Extra file refusal
            extra = at.out / 'rogue.txt'
            extra.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv153.verify_freeze(at)
            extra.unlink()

            # Mutation refusal
            frz_path = at.out / 'freeze.json'
            obj = json.loads(frz_path.read_text(encoding='utf-8'))
            obj['real_scores_read'] = True
            frz_path.write_text(json.dumps(obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv153.verify_freeze(at)

    def test_overlap_refusals(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub', 'overlap_pub_disc33'):
            with tempfile.TemporaryDirectory() as td:
                at = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit) as ctx:
                    mv153.freeze(at)
                self.assertIn('isolation violation', str(ctx.exception), msg=f'wrong error for {flag}')

    def test_nested_hybrid_smallest_w_tiebreak_and_zero_ood_peeking(self) -> None:
        # Identical logits => every w yields identical PR-AUC => smallest w (0.0) must win
        lg = np.array([2.0, 1.0, -1.0, -2.0], dtype=np.float64)
        yv = np.array([1, 1, 0, 0], dtype=np.int8)
        hyb = mv153._select_hybrid_w(lg, lg, yv)
        self.assertEqual(hyb['w_star'], 0.0)

        # Verify zero OOD peeking: changing Public OOD-01 does not alter Discovery hybrid params or tau_oof
        with tempfile.TemporaryDirectory() as td1:
            at1 = _build_synthetic_workspace(Path(td1))
            disc_full, pub_full, vec_dim = mv153._load_mv153_records(at1)
            disc_docs = sorted({r['doc'] for r in disc_full})
            pub_docs = sorted({r['doc'] for r in pub_full})
            d_secs = mv153.build_section_records(
                mv153._project_surface_records(disc_full, surface='all_student_eligible', mode='soft'),
            )
            p_secs_1 = mv153.build_section_records(
                mv153._project_surface_records(pub_full, surface='all_student_eligible', mode='soft'),
            )
            pub_full_mut = [{**r, 'bge_centered': r['bge_centered'] * -3.5 + 1.25} for r in pub_full]
            p_secs_2 = mv153.build_section_records(
                mv153._project_surface_records(pub_full_mut, surface='all_student_eligible', mode='soft'),
            )
            s1 = mv153.evaluate_surface(d_secs, disc_docs, p_secs_1, pub_docs, vec_dim=vec_dim, bootstrap_draws=10)
            s2 = mv153.evaluate_surface(d_secs, disc_docs, p_secs_2, pub_docs, vec_dim=vec_dim, bootstrap_draws=10)
            self.assertEqual(s1['discovery_cv']['hybrid_oof_folds'], s2['discovery_cv']['hybrid_oof_folds'])
            self.assertEqual(s1['public_ood']['frozen_transfer_hybrid_params'], s2['public_ood']['frozen_transfer_hybrid_params'])
            self.assertEqual(s1['discovery_cv']['calibration'], s2['discovery_cv']['calibration'])

    def test_end_to_end_synthetic_run_and_nested_hybrid_zero_ood_peeking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at = _build_synthetic_workspace(Path(td))
            mv153.freeze(at)

            # Run refuses if freeze is missing/mutated; succeeds cleanly on valid freeze
            res = mv153.run(at, bootstrap_draws=20)
            self.assertEqual(res['row'], 'MV-153')
            self.assertEqual(res['decision'], 'D-187')
            self.assertIn('results.json', sorted(p.name for p in at.out.iterdir()))

            # verify-freeze without --allow-step2 refuses once results.json exists, passes with --allow-step2
            with self.assertRaises(SystemExit):
                mv153.verify_freeze(at, allow_step2=False)
            vf2 = mv153.verify_freeze(at, allow_step2=True)
            self.assertTrue(vf2['ok'])

            # Check primary and secondary surfaces present
            for surface in ('all_student_eligible', 'teacher_eligible'):
                self.assertIn(surface, res['surfaces'])
            self.assertIn('soft', res['surfaces']['all_student_eligible'])
            self.assertIn('hard', res['surfaces']['all_student_eligible'])
            for arm_surface in ('teacher', 'student_soft', 'student_hard'):
                self.assertIn(arm_surface, res['surfaces']['teacher_eligible'])

            # Check primary surface metrics & Discovery-frozen tau_oof transfer (zero OOD peeking)
            prim = res['surfaces']['all_student_eligible']['soft']
            for arm in mv153.MODEL_ARMS:
                disc_arm = prim['discovery_cv']['operational']['arms'][arm]
                pub_arm = prim['public_ood']['operational']['arms'][arm]
                self.assertAlmostEqual(disc_arm['tau_oof'], pub_arm['tau_oof'], places=12)
                self.assertIn('precision_at_recall_50', disc_arm)
                self.assertIn('ff_clean_per_doc_at_r50', disc_arm)
                self.assertIn('max_recall_at_1ff_per_doc', disc_arm)
                self.assertIn('pr_auc', pub_arm)
                self.assertIn('roc_auc', pub_arm)
                self.assertIn('missing_pair_acc', prim['public_ood']['task_a'][arm])
                self.assertIn('presence_macro_auc', prim['public_ood']['task_b'][arm])

            # Check paired deltas exist
            for diff_name in ('d161_move_plus_marks_minus_bge_topic', 'hybrid_oof_minus_bge_topic', 'd161_move_cooc_minus_length_base_rate'):
                self.assertIn(diff_name, prim['public_ood']['task_b']['paired_diffs'])
                self.assertIn(diff_name, prim['discovery_cv']['task_b']['paired_diffs'])

            # Verify verdicts are valid strings
            self.assertIn(
                res['verdicts']['missing_move_g05_operational_verdict'],
                ('clears_g05_missing_move_bar', 'partial_operational_signal_below_g05', 'missing_move_insufficient_for_g05'),
            )
            self.assertIn(
                res['verdicts']['missing_move_beyond_topic_verdict'],
                ('d161_moves_add_beyond_topic', 'd161_moves_marginal_or_redundant_vs_topic'),
            )


if __name__ == '__main__':
    unittest.main()
