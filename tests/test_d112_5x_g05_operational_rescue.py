"""Tests for MV-93 Step 1: D-112 5x MV-84 & BGE-M3 G-05 Operational Rescue & Contextual Grounding Discovery."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from tests.test_d112_5x_g05_operational_discovery import (
    MARKS_9,
    ROLES_9,
    _build_synthetic_mv91_fixture,
    _sha256_file,
    _write_json,
)


def _write_synthetic_mv90_results(path: Path, fold_taus: list[float | None]) -> None:
    obj = {
        'row': 'MV-90',
        'gate': 'd112_5x_g04_operational_discovery',
        'block2_calibration_and_triage': {
            'full_5x': {
                'role': {
                    'selective_triage': {
                        'g04_10pct_policy': {
                            'fold_taus': fold_taus,
                        },
                    },
                },
            },
        },
    }
    _write_json(path, obj)


def _build_synthetic_mv93_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    sents_per_para: int = 3,
    dim: int = 16,
    seed: int = 93901,
    corrupt_labels_for_blindness: bool = False,
    corrupt_upstream_results_for_blindness: bool = False,
    run_mv91_for_parity: bool = False,
) -> dict:
    """Build synthetic MV-84 + MV-90 + MV-91 + v3-units + v3-vectors fixture for MV-93 tests."""
    fx91 = _build_synthetic_mv91_fixture(
        root,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        sents_per_para=sents_per_para,
        dim=dim,
        seed=seed,
        corrupt_labels_for_blindness=corrupt_labels_for_blindness,
    )
    mv90_results = root / 'mv90-r313' / 'results.json'
    mv91_results = fx91['mv91_out'] / 'results.json'
    mv93_out = root / 'mv93-r313'
    record_path = root / 'mv93_prereg.json'

    if corrupt_upstream_results_for_blindness:
        mv90_results.parent.mkdir(parents=True, exist_ok=True)
        mv91_results.parent.mkdir(parents=True, exist_ok=True)
        mv90_results.write_text('NOT_VALID_JSON_FORBIDDEN_IN_STEP1_MV90', encoding='utf-8')
        mv91_results.write_text('NOT_VALID_JSON_FORBIDDEN_IN_STEP1_MV91', encoding='utf-8')
    else:
        _write_synthetic_mv90_results(mv90_results, [0.55, 0.56, 0.54, 0.55, 0.57])
        if run_mv91_for_parity:
            g05.freeze(
                mv84_dir=fx91['mv84_dir'],
                units_path=fx91['units_path'],
                vectors_dir=fx91['vectors_dir'],
                out=fx91['mv91_out'],
                record_path=fx91['record_path'],
                expected_sha256=fx91['expected_sha256'],
            )
            g05.run(
                out=fx91['mv91_out'],
                mv84_dir=fx91['mv84_dir'],
                units_path=fx91['units_path'],
                vectors_dir=fx91['vectors_dir'],
                record_path=fx91['record_path'],
                expected_sha256=fx91['expected_sha256'],
                bootstrap_draws=20,
            )
        else:
            _write_json(mv91_results, {'row': 'MV-91', 'placeholder': True})

    expected_sha256 = {
        **fx91['expected_sha256'],
        'mv90': {'results.json': _sha256_file(mv90_results)},
        'mv91': {'results.json': _sha256_file(mv91_results)},
    }
    return {
        **fx91,
        'mv90_results_path': mv90_results,
        'mv91_results_path': mv91_results,
        'mv93_out': mv93_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
    }


class TestMV93G05OperationalRescue(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_and_label_or_results_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv93_fixture(
                Path(td),
                corrupt_labels_for_blindness=True,
                corrupt_upstream_results_for_blindness=True,
            )
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz_res = rescue.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    out=fx['mv93_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertEqual(frz_res['files'], ['freeze.json'])
                self.assertIs(frz_res['step2_run'], False)
                self.assertIs(frz_res['predictions_npz_loaded'], False)
                self.assertIs(frz_res['vectors_npy_loaded'], False)
                self.assertIs(frz_res['labels_inspected'], False)
                self.assertIs(frz_res['mv90_results_parsed'], False)
                self.assertIs(frz_res['mv91_results_parsed'], False)
                self.assertEqual(frz_res['cloud_spend_usd'], 0.0)

                ver_res = rescue.verify_freeze(
                    out=fx['mv93_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertIs(ver_res['ok'], True)
                self.assertEqual(sorted(p.name for p in fx['mv93_out'].iterdir()), ['freeze.json'])
                # Verify all 12 upstream files are pinned across 5 groups
                up = ver_res['freeze']['upstream_sha256']
                self.assertEqual(set(up), {'mv84', 'mv90', 'mv91', 'v3_units', 'v3_vectors'})
                self.assertEqual(sum(len(v) for v in up.values()), 12)

    def test_part_a_rescue_arms_zero_leakage_and_paired_deltas(self) -> None:
        rng = np.random.default_rng(93011)
        n_docs = 10
        dim = 12
        all_docs = [f'doc-{d:02d}' for d in range(n_docs)]
        fold_of_doc = {d: i % 5 for i, d in enumerate(all_docs)}

        p_protos = np.eye(3, dim)
        eligible_sections = []
        reversed_sections = []
        for doc in all_docs:
            for s_idx in range(2):
                paras: dict[int, list[dict]] = {}
                rev_paras: dict[int, list[dict]] = {}
                for p_idx in range(3):
                    recs = []
                    # Varying tightness per paragraph so bge_para_zscore differs from bge_centred_loo
                    noise_sd = 0.02 if p_idx == 0 else (0.15 if p_idx == 1 else 0.30)
                    for k_idx in range(4):
                        vec = p_protos[p_idx] * 3.0 + rng.normal(0.0, noise_sd, size=dim)
                        role_p8 = np.full(8, 0.02, dtype=np.float64)
                        role_p8[p_idx] = 0.86
                        recs.append({
                            'doc': doc,
                            'section': f'sec-{s_idx}',
                            'para_idx': p_idx,
                            'in_para_idx': k_idx,
                            'sent_idx': p_idx * 4 + k_idx,
                            'bge_vec': vec,
                            'role_p8': role_p8,
                        })
                    paras[p_idx] = recs
                    rev_paras[p_idx] = list(reversed(recs))
                eligible_sections.append(((doc, f'sec-{s_idx}'), paras))
                reversed_sections.append(((doc, f'sec-{s_idx}'), rev_paras))

        res = rescue.evaluate_part_a_placement_rescue(
            eligible_sections,
            all_docs=all_docs,
            fold_of_doc=fold_of_doc,
            n_folds=5,
            perturb_seed=rescue.PART_A_PERTURB_SEED,
            insert_seed=rescue.PART_A_INSERT_SEED,
            bootstrap_draws=40,
            bootstrap_seed=rescue.PART_A_SEED,
        )
        for task_key in ('task_a1_1to1', 'task_a2_full_enum'):
            task = res[task_key]
            for arm in ('bge_centred_loo', 'bge_para_zscore', 'bge_top2_margin', 'placement_rescue_oof'):
                self.assertIn(arm, task['arms'])
                m = task['arms'][arm]
                self.assertGreater(m['pr_auc']['figure'], 0.80)
                self.assertIn('tau_r50_by_fold', m['oof_thresholds'])
                self.assertIn('tau_1ff_by_fold', m['oof_thresholds'])
            self.assertIn('bge_local_adj', task['secondary_arms'])
            self.assertGreater(task['secondary_arms']['bge_local_adj']['pr_auc']['figure'], 0.70)

            # Verify OOF 4-feature logistic converged to <= 1e-12 on every fold
            for k in range(5):
                fi = task['placement_rescue_oof_folds'][str(k)]
                self.assertTrue(fi['converged'])
                self.assertLessEqual(fi['grad_norm'], 1e-12)
                self.assertEqual(len(fi['weights']), 4)

            # Verify paired deltas vs bge_centred_loo include both delta_pr_auc and delta_recall_at_1ff
            for arm in ('bge_para_zscore', 'bge_top2_margin', 'placement_rescue_oof', 'bge_local_adj'):
                d_key = f'{arm}_minus_bge_centred_loo'
                self.assertIn(d_key, task['paired_diffs_vs_bge'])
                self.assertIn('delta_pr_auc', task['paired_diffs_vs_bge'][d_key])
                self.assertIn('delta_recall_at_1ff', task['paired_diffs_vs_bge'][d_key])

        # Verify zero position/insertion-order leakage on primary arms via Task A2 (full enum)
        res_rev = rescue.evaluate_part_a_placement_rescue(
            reversed_sections,
            all_docs=all_docs,
            fold_of_doc=fold_of_doc,
            n_folds=5,
            perturb_seed=rescue.PART_A_PERTURB_SEED,
            insert_seed=rescue.PART_A_INSERT_SEED,
            bootstrap_draws=40,
            bootstrap_seed=rescue.PART_A_SEED,
        )
        for arm in ('bge_centred_loo', 'bge_para_zscore', 'bge_top2_margin', 'placement_rescue_oof'):
            p1 = res['task_a2_full_enum']['arms'][arm]['pr_auc']['figure']
            p2 = res_rev['task_a2_full_enum']['arms'][arm]['pr_auc']['figure']
            self.assertAlmostEqual(p1, p2, places=12)

        # Verify std_p floor = 0.05 on an identical-vector paragraph
        v_const = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        v_other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        toy_paras = {
            0: [{'bge_vec': v_const}, {'bge_vec': v_const}, {'bge_vec': v_const}],
            1: [{'bge_vec': v_other}, {'bge_vec': v_other}],
        }
        u_bge, p_bge = g05._placement_anomaly_scores_for_section(toy_paras, 'bge_vec')
        u_z, p_z = rescue._para_zscore_scores_for_section(toy_paras, u_bge, p_bge)
        # All LOO cosines in para 0 are 1.0 -> std = 0.0 -> floored at 0.05
        self.assertAlmostEqual(u_z[(0, 0)], u_bge[(0, 0)] / 0.05, places=12)
        self.assertAlmostEqual(p_z[(0, 0, 1)], p_bge[(0, 0, 1)] / 0.05, places=12)

    def test_part_b_rescue_policies_per_role_top1_and_length_gating(self) -> None:
        rng = np.random.default_rng(93021)
        n_docs = 10
        dim = 12
        all_docs = [f'doc-{d:02d}' for d in range(n_docs)]
        fold_of_doc = {d: i % 5 for i, d in enumerate(all_docs)}
        role_protos = rng.normal(0.0, 1.0, size=(8, dim))
        role_protos /= np.linalg.norm(role_protos, axis=1, keepdims=True)

        sections_mv84 = []
        for d_idx, doc in enumerate(all_docs):
            fold = fold_of_doc[doc]
            # 3 sections per doc with varying lengths: 3, 6, 9 sentences (tests ge5 & ge8 gating!)
            for s_idx, n_sents in enumerate((3, 6, 9)):
                # Strongly correlated role pairs: (0,1), (2,3), (4,5)
                base_pair = (d_idx + s_idx) % 3
                roles_present = [2 * base_pair, 2 * base_pair + 1, (2 * base_pair + 2) % 8]
                if n_sents >= 6:
                    roles_present.append((2 * base_pair + 3) % 8)
                recs = []
                for k_idx in range(n_sents):
                    r_idx = roles_present[k_idx % len(roles_present)]
                    p8 = np.full(8, 0.02, dtype=np.float64)
                    p8[r_idx] = 0.86
                    vec = role_protos[r_idx] + rng.normal(0.0, 0.15, size=dim)
                    recs.append({
                        'doc': doc,
                        'section': f'sec-{s_idx}',
                        'hard_role_idx': r_idx,
                        'role_p8': p8,
                        'bge_vec': vec,
                    })
                sections_mv84.append({
                    'doc': doc,
                    'section': f'sec-{s_idx}',
                    'fold': fold,
                    'recs': recs,
                    'm_set': {r['hard_role_idx'] for r in recs},
                })

        role_names = ROLES_9[:8]
        res = rescue.evaluate_part_b_missing_move_rescue(
            sections_mv84,
            role_names=role_names,
            all_docs=all_docs,
            fold_of_doc=fold_of_doc,
            n_folds=5,
            bootstrap_draws=30,
            bootstrap_seed=rescue.PART_B_SEED,
        )
        # Check base arms present
        for arm in ('length_base_rate', 'mv84_move_cooc', 'bge_topic', 'hybrid_oof'):
            self.assertIn(arm, res['base_raw_prob']['arms'])

        # Check all 8 roles in per_role_breakdown for both hybrid_oof and mv84_move_cooc
        for arm in ('hybrid_oof', 'mv84_move_cooc'):
            pb = res['per_role_breakdown'][arm]
            self.assertEqual(set(pb), set(role_names))
            for r_name in role_names:
                self.assertIn('pr_auc', pb[r_name])
                self.assertIn('delta_pr_auc_vs_base', pb[r_name])
                self.assertIn('precision_at_r50', pb[r_name])
                self.assertIn('recall_at_1ff', pb[r_name])

        # Check all 5 rescue policies on hybrid_oof & mv84_move_cooc
        for arm in ('hybrid_oof', 'mv84_move_cooc'):
            pols = res['policies'][arm]
            for pname in (
                'per_role_calibrated_oof',
                'top1_per_section',
                'len_gated_ge5',
                'len_gated_ge8',
                'len_gated_ge5_top1',
            ):
                self.assertIn(pname, pols)
                self.assertIn('precision_at_r50', pols[pname])
                self.assertIn('recall_at_1ff', pols[pname])
                self.assertIn('delta_pr_auc_vs_base', pols[pname])

        # Length-gated instance counts strictly shrink: all > ge5 > ge8 > 0
        n_all = res['base_raw_prob']['arms']['hybrid_oof']['counts']['n_positives']
        n_ge5 = res['policies']['hybrid_oof']['len_gated_ge5']['counts']['n_positives']
        n_ge8 = res['policies']['hybrid_oof']['len_gated_ge8']['counts']['n_positives']
        self.assertGreater(n_all, n_ge5)
        self.assertGreater(n_ge5, n_ge8)
        self.assertGreater(n_ge8, 0)

        # Direct unit check of top1_per_section tie-break and positive suppression
        # Unperturbed section has absent roles {1, 2, 3} with scores {1: 0.7, 2: 0.7, 3: 0.4} -> role 1 wins (lowest idx)
        best_r = rescue._argmax_role_tiebreak({1: 0.7, 2: 0.7, 3: 0.4})
        self.assertEqual(best_r, 1)
        best_r2 = rescue._argmax_role_tiebreak({1: 0.7, 2: 0.7 + 1e-6, 3: 0.4})
        self.assertEqual(best_r2, 2)

    def test_part_c_contextual_and_confidence_ladder_exact_firing_and_fail_closed(self) -> None:
        # Hand-crafted paragraphs to verify exact firing of C0, C1, C2, C3, C4, C5, C5_high_conf
        all_docs = ['doc-0', 'doc-1']
        fold_taus = [0.80, 0.80, 0.80, 0.80, 0.80]

        def _rec(
            doc: str,
            sec: str,
            p_idx: int,
            in_p: int,
            role: str,
            *,
            p_role_max: float = 0.90,
            cites: int = 0,
            hedged: int = 0,
            quant: int = 0,
            p_cites: float | None = None,
            p_hedged: float | None = None,
            p_quant: float | None = None,
            t_role: str | None = None,
            t_cites: int | None = None,
            t_hedged: int | None = None,
            t_quant: int | None = None,
            fold: int = 0,
        ) -> dict:
            pc = (0.85 if cites else 0.05) if p_cites is None else p_cites
            ph = (0.85 if hedged else 0.05) if p_hedged is None else p_hedged
            pq = (0.85 if quant else 0.05) if p_quant is None else p_quant
            return {
                'doc': doc,
                'section': sec,
                'para_idx': p_idx,
                'in_para_idx': in_p,
                'sent_idx': p_idx * 10 + in_p,
                'fold': fold,
                'mv84_role': role,
                'p_role_max': p_role_max,
                'mv84_mark_probs': {
                    'cites_source': pc,
                    'hedged': ph,
                    'quantified': pq,
                    'boosted': 0.05,
                },
                'teacher_role': role if t_role is None else t_role,
                'teacher_marks': {
                    'cites_source': cites if t_cites is None else t_cites,
                    'hedged': hedged if t_hedged is None else t_hedged,
                    'quantified': quant if t_quant is None else t_quant,
                    'boosted': 0,
                },
            }

        records = [
            # Para (doc-0, s0, 0): ungrounded finding at idx 0, distant cites_source at idx 4 (|4-0| = 4 > 2)
            # -> C0 fires on idx 0, C1..C5 do NOT fire because paragraph has cites_source == 1!
            _rec('doc-0', 's0', 0, 0, 'report_finding_or_observation'),
            _rec('doc-0', 's0', 0, 4, 'provide_background_or_context', cites=1),
            # Para (doc-0, s0, 1): ungrounded finding at idx 0, describe_method_or_procedure at idx 1
            # -> C0 fires on idx 0 (method does not block C0), C1..C5 do NOT fire (method blocks C1..C5)!
            _rec('doc-0', 's0', 1, 0, 'report_finding_or_observation'),
            _rec('doc-0', 's0', 1, 1, 'describe_method_or_procedure'),
            # Para (doc-0, s0, 2): ungrounded explain_mechanism_or_cause, high confidence (0.90 >= 0.80, p_cites=0.05, p_hedged=0.05)
            # -> C0=1, C1=1, C2=0 (not finding), C3=1, C4=0, C5=1, C5_high_conf=1
            _rec('doc-0', 's0', 2, 0, 'explain_mechanism_or_cause', p_role_max=0.90),
            # Para (doc-1, s0, 0): ungrounded finding, LOW confidence (p_role_max=0.70 < 0.80) AND p_cites=0.25 (>= 0.20)
            # -> C0=1, C1=1, C2=1, C3=0, C4=0, C5=1, C5_high_conf=0
            _rec('doc-1', 's0', 0, 0, 'report_finding_or_observation', p_role_max=0.70, p_cites=0.25),
            # Para (doc-1, s0, 1): ungrounded finding, HIGH confidence (p_role_max=0.92, p_cites=0.05, p_hedged=0.05)
            # -> C0=1, C1=1, C2=1, C3=1, C4=1, C5=1, C5_high_conf=1
            _rec('doc-1', 's0', 1, 0, 'report_finding_or_observation', p_role_max=0.92),
        ]

        res = rescue.evaluate_part_c_contextual_grounding(
            records,
            mv90_role_fold_taus=fold_taus,
            all_docs=all_docs,
            bootstrap_draws=20,
            bootstrap_seed=rescue.PART_C_SEED,
        )
        rules = res['rules']
        self.assertEqual(rules['C0']['mv84']['total_flags'], 5)
        self.assertEqual(rules['C1']['mv84']['total_flags'], 3)
        self.assertEqual(rules['C2']['mv84']['total_flags'], 2)
        self.assertEqual(rules['C3']['mv84']['total_flags'], 2)
        self.assertEqual(rules['C4']['mv84']['total_flags'], 1)
        self.assertEqual(rules['C5']['mv84']['total_flags'], 3)
        self.assertEqual(rules['C5_high_conf']['mv84']['total_flags'], 2)
        # C3 & C4 have accepted_subset diagnostic; C5 & C5_high_conf have all_paras diagnostic
        self.assertIn('accepted_subset', rules['C3'])
        self.assertIn('accepted_subset', rules['C4'])
        self.assertIn('all_paras', rules['C5'])
        self.assertIn('all_paras', rules['C5_high_conf'])
        self.assertEqual(rules['C5']['n_fully_agreed_paras'], 5)

        # Fail closed if zero fully_agreed_paras exist
        disagreed_records = []
        for r in records:
            rr = dict(r)
            rr['teacher_role'] = None
            disagreed_records.append(rr)
        with self.assertRaises(SystemExit):
            rescue.evaluate_part_c_contextual_grounding(
                disagreed_records,
                mv90_role_fold_taus=fold_taus,
                all_docs=all_docs,
                bootstrap_draws=10,
                bootstrap_seed=rescue.PART_C_SEED,
            )

        # Fail closed on missing/malformed/non-finite MV-90 fold_taus
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'mv90.json'
            _write_synthetic_mv90_results(p, [0.8, 0.8, None, 0.8, 0.8])
            with self.assertRaises(SystemExit):
                rescue.load_mv90_role_cutoffs(p)
            _write_synthetic_mv90_results(p, [0.8, 0.8, 0.8])
            with self.assertRaises(SystemExit):
                rescue.load_mv90_role_cutoffs(p)
            _write_json(p, {'row': 'MV-90'})
            with self.assertRaises(SystemExit):
                rescue.load_mv90_role_cutoffs(p)

    def test_evaluate_verdicts_all_branches_exhaustive(self) -> None:
        def _arm(p50: float, r50: float, ff50: float, p1: float = 0.5, r1: float = 0.2, ff1: float = 0.9, pr: float = 0.5) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
                'precision_at_1ff': {'figure': p1},
                'recall_at_1ff': {'figure': r1},
                'realized_ff_per_doc_at_1ff': {'figure': ff1},
                'pr_auc': {'figure': pr},
            }

        def _make_part_a(
            p50: float, r50: float, ff50: float, d_pr_lo: float, d_r1_lo: float,
        ) -> dict:
            base = _arm(0.30, 0.50, 5.0)
            bad = _arm(0.30, 0.50, 5.0)
            cand = _arm(p50, r50, ff50)
            zero_diff = {'delta_pr_auc': {'figure': 0.0, 'ci_lo': -0.05}, 'delta_recall_at_1ff': {'figure': 0.0, 'ci_lo': -0.05}}
            cand_diff = {'delta_pr_auc': {'figure': 0.1, 'ci_lo': d_pr_lo}, 'delta_recall_at_1ff': {'figure': 0.1, 'ci_lo': d_r1_lo}}
            return {
                'task_a1_1to1': {
                    'arms': {
                        'bge_centred_loo': base,
                        'bge_para_zscore': bad,
                        'bge_top2_margin': cand,
                        'placement_rescue_oof': bad,
                    },
                    'paired_diffs_vs_bge': {
                        'bge_para_zscore_minus_bge_centred_loo': zero_diff,
                        'bge_top2_margin_minus_bge_centred_loo': cand_diff,
                        'placement_rescue_oof_minus_bge_centred_loo': zero_diff,
                    },
                },
            }

        def _make_part_b(
            p50: float, r50: float, ff50: float, p1: float, r1: float, ff1: float, d_pr_lo: float,
        ) -> dict:
            bad = {**_arm(0.4, 0.5, 5.0, 0.5, 0.1, 1.0), 'delta_pr_auc_vs_base': {'figure': 0.0, 'ci_lo': -0.05}}
            cand = {**_arm(p50, r50, ff50, p1, r1, ff1), 'delta_pr_auc_vs_base': {'figure': 0.1, 'ci_lo': d_pr_lo}}
            return {
                'policies': {
                    'hybrid_oof': {
                        'per_role_calibrated_oof': bad,
                        'top1_per_section': bad,
                        'len_gated_ge5': cand,
                        'len_gated_ge8': bad,
                        'len_gated_ge5_top1': bad,
                    },
                },
            }

        def _make_part_c(fpd: float, kap: float, kap_lo: float) -> dict:
            bad = {
                'mv84': {'flags_per_doc': {'mean': 25.0}},
                'primary_agreement': {'kappa': {'figure': 0.40, 'ci_lo': 0.30}},
            }
            cand = {
                'mv84': {'flags_per_doc': {'mean': fpd}},
                'primary_agreement': {'kappa': {'figure': kap, 'ci_lo': kap_lo}},
            }
            return {
                'rules': {
                    'C0': bad,
                    'C1': bad,
                    'C2': bad,
                    'C3': cand,
                    'C4': bad,
                    'C5': bad,
                    'C5_high_conf': bad,
                },
            }

        # Branch 1 (all rescued)
        v1 = rescue.evaluate_verdicts(
            _make_part_a(0.75, 0.52, 0.90, -0.01, -0.01),
            _make_part_b(0.72, 0.51, 0.95, 0.60, 0.20, 1.0, 0.02),
            _make_part_c(8.5, 0.65, 0.55),
        )
        self.assertEqual(v1['placement_rescue_verdict'], 'placement_rescued_to_g05_bar')
        self.assertEqual(v1['missing_move_rescue_verdict'], 'missing_move_rescued_to_g05_bar')
        self.assertEqual(v1['unsupported_rescue_verdict'], 'unsupported_rescued_actionable_and_faithful')

        # Branch 2 (middle tier for all 3)
        v2 = rescue.evaluate_verdicts(
            _make_part_a(0.50, 0.52, 3.0, 0.01, 0.01),
            _make_part_b(0.55, 0.51, 3.0, 0.88, 0.35, 1.10, 0.02),
            _make_part_c(8.5, 0.62, 0.45),  # kappa_ci_lo < 0.50 -> middle tier!
        )
        self.assertEqual(v2['placement_rescue_verdict'], 'placement_improved_but_still_below_g05_bar')
        self.assertEqual(v2['missing_move_rescue_verdict'], 'missing_move_high_precision_subset_viable')
        self.assertEqual(v2['unsupported_rescue_verdict'], 'unsupported_volume_reduced_below_kappa_bar')

        # Branch 3 (bottom tier for all 3, including edge cases)
        v3 = rescue.evaluate_verdicts(
            _make_part_a(0.50, 0.52, 3.0, 0.01, -0.01),  # only delta_pr_auc > 0, not delta_recall_at_1ff
            _make_part_b(0.55, 0.51, 3.0, 0.88, 0.35, 1.25, 0.02),  # realized_ff > 1.2 -> bottom tier
            _make_part_c(12.0, 0.70, 0.60),  # flags_per_doc > 10.0 -> bottom tier
        )
        self.assertEqual(v3['placement_rescue_verdict'], 'placement_unrescued_confirm_slow_layer')
        self.assertEqual(v3['missing_move_rescue_verdict'], 'missing_move_below_bar_confirm_slow_layer')
        self.assertEqual(v3['unsupported_rescue_verdict'], 'unsupported_still_high_volume_needs_slow_layer')

    def test_fail_closed_verify_freeze_and_run_on_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv93_fixture(Path(td))
            rescue.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv93_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            # 1. Extra file in out dir fails verify_freeze
            extra = fx['mv93_out'] / 'unexpected.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                rescue.verify_freeze(
                    out=fx['mv93_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            extra.unlink()

            # 2. Mutated preregistration record fails verify_freeze & run
            orig_rec = fx['record_path'].read_text(encoding='utf-8')
            rec_obj = json.loads(orig_rec)
            rec_obj['bootstrap_draws'] = 999
            _write_json(fx['record_path'], rec_obj)
            with self.assertRaises(SystemExit):
                rescue.verify_freeze(
                    out=fx['mv93_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            with self.assertRaises(SystemExit):
                rescue.run(
                    out=fx['mv93_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=10,
                )
            fx['record_path'].write_text(orig_rec, encoding='utf-8')

            # 3. Mutated mv90/results.json fails verify_freeze & run
            orig_mv90 = fx['mv90_results_path'].read_text(encoding='utf-8')
            fx['mv90_results_path'].write_text(orig_mv90 + ' ', encoding='utf-8')
            with self.assertRaises(SystemExit):
                rescue.verify_freeze(
                    out=fx['mv93_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            fx['mv90_results_path'].write_text(orig_mv90, encoding='utf-8')

            # 4. Mutated code_sha256 in freeze.json fails verify_freeze
            frz_path = fx['mv93_out'] / 'freeze.json'
            orig_frz = frz_path.read_text(encoding='utf-8')
            frz_obj = json.loads(orig_frz)
            frz_obj['code_sha256'][Path(rescue.__file__).name] = '0' * 64
            _write_json(frz_path, frz_obj)
            with self.assertRaises(SystemExit):
                rescue.verify_freeze(
                    out=fx['mv93_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            frz_path.write_text(orig_frz, encoding='utf-8')

    def test_end_to_end_synthetic_freeze_verify_and_run_with_mv91_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv93_fixture(Path(td), run_mv91_for_parity=True)
            rescue.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv93_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            ver = rescue.verify_freeze(
                out=fx['mv93_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            self.assertTrue(ver['ok'])

            res = rescue.run(
                out=fx['mv93_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertTrue(res['step2_run'])
            self.assertTrue(res['mv91_parity_verified'])
            self.assertLessEqual(res['mv91_parity_max_abs_diff'], 1e-12)
            self.assertTrue((fx['mv93_out'] / 'results.json').is_file())
            self.assertIn(
                res['verdicts']['placement_rescue_verdict'],
                (
                    'placement_rescued_to_g05_bar',
                    'placement_improved_but_still_below_g05_bar',
                    'placement_unrescued_confirm_slow_layer',
                ),
            )
            self.assertIn(
                res['verdicts']['missing_move_rescue_verdict'],
                (
                    'missing_move_rescued_to_g05_bar',
                    'missing_move_high_precision_subset_viable',
                    'missing_move_below_bar_confirm_slow_layer',
                ),
            )
            self.assertIn(
                res['verdicts']['unsupported_rescue_verdict'],
                (
                    'unsupported_rescued_actionable_and_faithful',
                    'unsupported_volume_reduced_below_kappa_bar',
                    'unsupported_still_high_volume_needs_slow_layer',
                ),
            )


if __name__ == '__main__':
    unittest.main()
