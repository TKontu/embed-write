"""Tests-first unit suite for MV-81 Step 1 (experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-64 + MV-67 + MV-73 + MV-33 + ModernBERT-large fixtures carrying distinct
private sentinel strings and non-eval context sentences (n_sents > eval_sentences) to verify:
- ModernBERT-large path/revision/SHA-256 pinning, mark_pos_weights={'scope_or_limitation': 5.0,
  'boosted': 10.0}, verbatim MV-76 loss_weights (role=1.0, each of 9 marks=1/9, sum 2.0),
  arms=['shared'], lr=5e-5, include_heading_and_para_marks=False, max_replacements=3,
  fresh seeds 81001..81006 disjoint from all prior rehearsals (including MV-76, MV-77, MV-79, MV-80),
- deterministic byte-identical freeze() producing strictly the 7 Step 1 private files +
  preregistration JSON with 0 fits, 0 requests, $0.00 USD, verbatim data/fold parity with MV-76,
  weighted class_share_loss on scope_or_limitation & boosted and unchanged class_share_loss on
  role & the 7 passing marks, and zero private token leaks,
- synthetic end-to-end freeze -> move_tagger_multi.plan -> compare covering
  pooled_3x_vs_mv76_shared, rare_marks_calibrated_vs_mv76 (kappa_050, kappa_oof, pr_auc, roc_auc,
  paired bootstrap deltas), and mv67/mv64/mv73_subset_vs_mv76 with non-eval context sentences
  (n_sents > eval_sentences) and independent paired-bootstrap / AP math verification,
- exhaustive evaluate_verdict coverage across adopt_rare_pos_weights_for_5x,
  partial_gain_needs_more_positives (both delta_oof_ci_lo and delta_pr_auc_ci_lo branches),
  and neutral_or_regressed_keep_unweighted (role regression, passing-mark floor & drop regression,
  and no-rare-gain branches),
- shared-arm train_floor verification passing >= 0.60 and refusing < 0.60 / None agreement,
- negative overlap, tamper, and incomplete predictions.json refusals,
- CLI freeze and compare argument forwarding.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_pooled_3x_large_rare_posweight_rehearsal as d112rpw
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_large_role2x_rehearsal as d112r2x
from experiments import d112_pooled_3x_marks_rehearsal as d112p3m
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112w3
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import moves_inventory as mi
from tests.test_d112_pooled_3x_large_role2x_rehearsal import (
    _add_non_eval_context_sentences,
    _independent_paired_bootstrap,
    _write_shared_fold_models_and_predictions,
)
from tests.test_d112_pooled_3x_rehearsal import (
    _make_synthetic_3x_fixture,
    _write_predictions_pair,
)


def _make_verdict_inputs(
    *,
    role_pooled: float = 0.695,
    role_baseline: float = 0.691,
    role_delta: float = 0.004,
    role_ci: tuple[float, float] = (-0.005, 0.014),
    mark_overrides: dict[str, tuple[float, tuple[float, float]]] | None = None,
    rare_overrides: dict[str, dict] | None = None,
) -> tuple[dict, dict]:
    """Build synthetic pooled_3x_vs_mv76_shared and rare_marks_calibrated_vs_mv76 blocks."""
    metrics: dict[str, dict] = {
        'shared__role': {
            'pooled': {'figure': role_pooled, 'interval': [role_pooled - 0.02, role_pooled + 0.02]},
            'baseline': {'figure': role_baseline, 'interval': [role_baseline - 0.02, role_baseline + 0.02]},
            'delta': {'figure': role_delta, 'interval': [role_ci[0], role_ci[1]]},
        },
    }
    overrides = mark_overrides or {}
    for m in d112rpw.D112_V3_MARKS:
        if m in overrides:
            m_pooled, m_d_ci = overrides[m]
        elif m in d112rpw.PASSING_MARKS:
            m_pooled, m_d_ci = 0.72, (-0.010, 0.012)
        else:
            m_pooled, m_d_ci = 0.35, (-0.030, 0.050)
        metrics[f'shared__{m}'] = {
            'pooled': {'figure': m_pooled, 'interval': [m_pooled - 0.03, m_pooled + 0.03]},
            'baseline': {'figure': m_pooled, 'interval': [m_pooled - 0.03, m_pooled + 0.03]},
            'delta': {'figure': 0.5 * (m_d_ci[0] + m_d_ci[1]), 'interval': [m_d_ci[0], m_d_ci[1]]},
        }

    r_overrides = rare_overrides or {}
    rare_marks: dict[str, dict] = {}
    for m in d112rpw.RARE_MARKS:
        ov = r_overrides.get(m, {})
        k050 = ov.get('kappa_050', 0.25)
        koof = ov.get('kappa_oof', 0.35)
        d_best_ci = ov.get('delta_best_ci', (-0.02, 0.05))
        d_oof_ci = ov.get('delta_oof_ci', (-0.02, 0.05))
        d_pr_ci = ov.get('delta_pr_auc_ci', (-0.02, 0.05))
        rare_marks[m] = {
            'mv81_kappa_050': {'figure': k050, 'interval': [k050 - 0.05, k050 + 0.05]},
            'mv76_kappa_050': {'figure': 0.18, 'interval': [0.10, 0.26]},
            'delta_050': {'figure': k050 - 0.18, 'interval': [-0.02, 0.10]},
            'mv81_kappa_oof': {'figure': koof, 'interval': [koof - 0.05, koof + 0.05]},
            'mv76_kappa_oof': {'figure': 0.30, 'interval': [0.20, 0.40]},
            'delta_oof': {'figure': koof - 0.30, 'interval': [d_oof_ci[0], d_oof_ci[1]]},
            'mv81_best_kappa': {'figure': max(k050, koof), 'interval': [max(k050, koof) - 0.05, max(k050, koof) + 0.05]},
            'mv76_best_kappa': {'figure': 0.30, 'interval': [0.20, 0.40]},
            'delta_best': {'figure': max(k050, koof) - 0.30, 'interval': [d_best_ci[0], d_best_ci[1]]},
            'mv81_pr_auc': {'figure': 0.40, 'interval': [0.30, 0.50]},
            'mv76_pr_auc': {'figure': 0.28, 'interval': [0.20, 0.36]},
            'delta_pr_auc': {'figure': 0.12, 'interval': [d_pr_ci[0], d_pr_ci[1]]},
            'mv81_roc_auc': 0.85,
            'mv76_roc_auc': 0.80,
            'delta_roc_auc': 0.05,
        }

    return {'metrics': metrics}, {'marks': rare_marks}


class D112Pooled3xLargeRarePosweightRehearsalTests(unittest.TestCase):
    def test_build_config_rare_pos_weights_mv76_loss_weights_and_fresh_disjoint_seeds(self):
        self.assertEqual(d112rpw.ROW, 'MV-81')
        self.assertEqual(d112rpw.GATE, 'd112_pooled_3x_large_rare_posweight_rehearsal')
        self.assertEqual(d112rpw.OUT, Path('/work/embed-write/output/moves/mv81-r313'))
        self.assertEqual(d112rpw.MODERNBERT_LARGE_DIR, d112p3l.MODERNBERT_LARGE_DIR)
        self.assertEqual(d112rpw.MODERNBERT_LARGE_SHA256, d112p3l.MODERNBERT_LARGE_SHA256)
        self.assertEqual(
            d112rpw.RARE_MARK_POS_WEIGHTS,
            {'scope_or_limitation': 5.0, 'boosted': 10.0},
        )
        self.assertEqual(d112rpw.RARE_MARKS, ('scope_or_limitation', 'boosted'))
        self.assertEqual(
            d112rpw.PASSING_MARKS,
            (
                'hedged',
                'cites_source',
                'quantified',
                'evaluative',
                'comparative_or_contrastive',
                'causal_or_explanatory',
                'signposting_or_metadiscourse',
            ),
        )
        self.assertEqual(d112rpw.ARMS, ['shared'])
        self.assertEqual(d112rpw.SELECTED_LR, 5e-5)
        self.assertFalse(d112rpw.INCLUDE_HEADING_AND_PARA_MARKS)
        self.assertEqual(d112rpw.BASE_SEEDS, [81001, 81002, 81003])
        self.assertEqual(d112rpw.REPLACEMENT_SEEDS, [81004, 81005, 81006])
        self.assertEqual(
            d112rpw.STALL_RULE,
            {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
        )
        self.assertEqual(
            d112rpw.SUBSET_BOOTSTRAP_SEEDS,
            {
                'pooled_3x': 81100,
                'mv67_subset': 81100,
                'mv64_subset': 81200,
                'mv73_subset': 81300,
            },
        )

        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_3x_fixture(Path(td))
            cfg = d112rpw.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg, fx['mark_names'])

            # Verbatim MV-76 1:1 loss_weights
            lw = validated['heads']['loss_weights']
            self.assertEqual(lw['role'], 1.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 9.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 2.0, places=12)

            # Controlled factor: rare mark_pos_weights only
            self.assertEqual(
                validated['heads']['mark_pos_weights'],
                {'scope_or_limitation': 5.0, 'boosted': 10.0},
            )

            self.assertEqual(validated['arms'], ['shared'])
            self.assertFalse(validated['input']['include_heading_and_para_marks'])
            self.assertEqual(validated['training']['learning_rate'], 5e-5)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            self.assertEqual(validated['training']['sections_per_update'], 1)
            self.assertEqual(validated['training']['seeds'], [81001, 81002, 81003])
            self.assertEqual(validated['training']['replacement_seeds'], [81004, 81005, 81006])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 81100)
            self.assertEqual(validated['evaluation']['min_train_floor'], 0.60)
            for h in validated['heads']['active']:
                self.assertEqual(
                    validated['stall'][h],
                    {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
                )

            prior_seeds = (
                set(d112m.BASE_SEEDS) | set(d112m.REPLACEMENT_SEEDS) | {d112m.BOOTSTRAP_SEED}
                | set(d112b.BASE_SEEDS) | set(d112b.REPLACEMENT_SEEDS) | {d112b.BOOTSTRAP_SEED}
                | set(d112v3.BASE_SEEDS) | set(d112v3.REPLACEMENT_SEEDS) | {d112v3.BOOTSTRAP_SEED}
                | set(d112w3.BASE_SEEDS) | set(d112w3.REPLACEMENT_SEEDS) | {d112w3.BOOTSTRAP_SEED}
                | set(d112p.BASE_SEEDS) | set(d112p.REPLACEMENT_SEEDS) | {d112p.BOOTSTRAP_SEED}
                | set(d112p3.BASE_SEEDS) | set(d112p3.REPLACEMENT_SEEDS)
                | set(d112p3.SUBSET_BOOTSTRAP_SEEDS.values())
                | set(d112p3l.BASE_SEEDS) | set(d112p3l.REPLACEMENT_SEEDS)
                | set(d112p3l.SUBSET_BOOTSTRAP_SEEDS.values())
                | set(d112p3m.BASE_SEEDS) | set(d112p3m.REPLACEMENT_SEEDS)
                | set(d112p3m.SUBSET_BOOTSTRAP_SEEDS.values())
                | set(d112cal.BOOTSTRAP_SEEDS.values())
                | set(d112r2x.BASE_SEEDS) | set(d112r2x.REPLACEMENT_SEEDS)
                | set(d112r2x.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            mv81_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | set(d112rpw.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            self.assertTrue(prior_seeds.isdisjoint(mv81_seeds))

    def test_end_to_end_freeze_plan_weighted_csl_and_compare_with_non_eval_context(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            _add_non_eval_context_sentences(fx)

            out_mv81 = root / 'mv81'
            out_mv76 = root / 'mv76'
            rec_mv81 = root / 'prereg_mv81.json'

            common = dict(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112p3l.freeze(out=out_mv76, record_path=None, **common)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res81 = d112rpw.freeze(
                    out=out_mv81,
                    record_path=rec_mv81,
                    expected_mv76_data_sha256=None,
                    **common,
                )

            # Strictly 7 Step 1 files in out_mv81
            expected_files = {
                'sections_compat.jsonl',
                'report_compat.json',
                'table_compat.jsonl',
                'slice_map.json',
                'config.json',
                'plan.json',
                'freeze.json',
            }
            self.assertEqual({p.name for p in out_mv81.iterdir()}, expected_files)

            # Byte-identical dataset & fold artifacts vs MV-76
            for name in ('sections_compat.jsonl', 'table_compat.jsonl', 'slice_map.json'):
                self.assertEqual(
                    (out_mv81 / name).read_bytes(),
                    (out_mv76 / name).read_bytes(),
                    f'{name} differs from MV-76',
                )

            # Verify weighted class_share_loss on scope_or_limitation & boosted and identical on role & 7 passing marks
            plan81_json = json.loads((out_mv81 / 'plan.json').read_text(encoding='utf-8'))
            plan76_json = json.loads((out_mv76 / 'plan.json').read_text(encoding='utf-8'))
            self.assertEqual(plan81_json['token_ids_sha256'], plan76_json['token_ids_sha256'])
            self.assertEqual(plan81_json['targets_sha256'], plan76_json['targets_sha256'])
            for f_idx in range(plan81_json['folds']):
                csl81 = plan81_json['class_share_loss'][f_idx]
                csl76 = plan76_json['class_share_loss'][f_idx]
                self.assertEqual(csl81['role'], csl76['role'])
                for m in d112rpw.PASSING_MARKS:
                    self.assertEqual(csl81[m], csl76[m])
                for m in d112rpw.RARE_MARKS:
                    self.assertNotEqual(csl81[m], csl76[m])

            # Zero fits, zero requests, $0.00 USD, 15 base fits / 30 max
            self.assertEqual(res81['row'], 'MV-81')
            self.assertEqual(res81['fits_run'], 0)
            self.assertEqual(res81['requests_sent'], 0)
            self.assertEqual(res81['cloud_spend_usd'], 0.0)
            self.assertEqual(res81['arms'], ['shared'])
            self.assertEqual(res81['mark_pos_weights'], {'scope_or_limitation': 5.0, 'boosted': 10.0})
            self.assertEqual(res81['planned_fits']['base_final'], 15)
            self.assertEqual(res81['planned_fits']['max_with_replacements'], 30)

            # Privacy guard on freeze + preregistration
            combined = '\n'.join([
                (out_mv81 / 'freeze.json').read_text(encoding='utf-8'),
                rec_mv81.read_text(encoding='utf-8'),
                json.dumps(res81, ensure_ascii=False),
                buf.getvalue(),
            ])
            for forbidden in [
                *fx['doc_ids'],
                *fx['doc_slugs'],
                *fx['section_ids'],
                fx['secret_corpus_token'],
            ]:
                self.assertNotIn(forbidden, combined)

            # Confirm non-eval context sentences exist (n_sents > eval_sentences)
            plan81, sha81 = mtm._planned(out_mv81)
            plan76, sha76 = mtm._planned(out_mv76)
            self.assertGreater(len(plan81.eval_mask), sum(plan81.eval_mask))
            self.assertEqual(len(plan81.eval_mask), len(plan76.eval_mask))

            _write_shared_fold_models_and_predictions(
                out_mv81, plan81, sha81, accuracy=0.95, seed=811, train_agreement=0.90
            )
            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.65, seed=812)

            cmp_path = root / 'mv81_compare.json'
            cmp_res = d112rpw.compare(
                pooled_dir=out_mv81,
                mv76_dir=out_mv76,
                bootstrap_draws=120,
                out_path=cmp_path,
            )
            self.assertTrue(cmp_path.is_file())
            serialized = json.dumps(cmp_res, allow_nan=False)
            for forbidden in [*fx['doc_ids'], *fx['doc_slugs'], *fx['section_ids'], fx['secret_corpus_token']]:
                self.assertNotIn(forbidden, serialized)

            # Verify shared train_floor summary recorded and passing
            self.assertTrue(cmp_res['shared_train_floor']['ok'])
            self.assertEqual(cmp_res['shared_train_floor']['bar'], 0.60)

            # Verify all 5 comparison blocks are present
            expected_comparisons = {
                'pooled_3x_vs_mv76_shared',
                'rare_marks_calibrated_vs_mv76',
                'mv67_subset_vs_mv76',
                'mv64_subset_vs_mv76',
                'mv73_subset_vs_mv76',
            }
            self.assertEqual(set(cmp_res['comparisons'].keys()), expected_comparisons)

            expected_shared_heads = {'shared__role', *(f'shared__{m}' for m in fx['mark_names'])}
            for key, expected_seed in (
                ('pooled_3x_vs_mv76_shared', 81100),
                ('mv67_subset_vs_mv76', 81100),
                ('mv64_subset_vs_mv76', 81200),
                ('mv73_subset_vs_mv76', 81300),
            ):
                blk = cmp_res['comparisons'][key]
                self.assertTrue(blk['folds_identical'])
                self.assertEqual(blk['bootstrap_seed'], expected_seed)
                self.assertEqual(set(blk['metrics'].keys()), expected_shared_heads)
                self.assertGreater(blk['metrics']['shared__role']['delta']['figure'], 0.0)

            # Independently verify pooled_3x_vs_mv76_shared role bootstrap math
            slice_entries = json.loads((out_mv81 / 'slice_map.json').read_text(encoding='utf-8'))['entries']
            idx81 = d112p._plan_key_to_index(plan81)
            idx76 = d112p._plan_key_to_index(plan76)
            eval_docs, eval_truth, p_idx, b_idx = [], [], [], []
            for k_str in slice_entries:
                doc, sec, sent_s = k_str.split('\t')
                key = (doc, sec, int(sent_s))
                g81, g76 = idx81[key], idx76[key]
                if not plan81.eval_mask[g81]:
                    continue
                t81, t76 = plan81.truth['role'][g81], plan76.truth['role'][g76]
                if t81 is None or t76 is None:
                    continue
                eval_docs.append(doc)
                eval_truth.append(t81)
                p_idx.append(g81)
                b_idx.append(g76)
            with (
                np.load(out_mv81 / 'predictions.npz') as npz81,
                np.load(out_mv76 / 'predictions.npz') as npz76,
            ):
                p_preds = mtm._predicted_classes(npz81['shared__role'][:, p_idx, :].mean(axis=0), plan81.head_classes['role'])
                b_preds = mtm._predicted_classes(npz76['shared__role'][:, b_idx, :].mean(axis=0), plan76.head_classes['role'])

                indep = _independent_paired_bootstrap(eval_docs, p_preds, b_preds, eval_truth, draws=120, seed=81100)
                p_cmp = cmp_res['comparisons']['pooled_3x_vs_mv76_shared']['metrics']['shared__role']
                for field in ('pooled', 'baseline', 'delta'):
                    self.assertAlmostEqual(p_cmp[field]['figure'], indep[field]['figure'], places=12)
                    self.assertAlmostEqual(p_cmp[field]['interval'][0], indep[field]['interval'][0], places=12)
                    self.assertAlmostEqual(p_cmp[field]['interval'][1], indep[field]['interval'][1], places=12)

                # Independently verify rare_marks_calibrated_vs_mv76 metrics for both rare marks
                rare_blk = cmp_res['comparisons']['rare_marks_calibrated_vs_mv76']
                self.assertTrue(rare_blk['folds_identical'])
                self.assertEqual(rare_blk['threshold_grid_size'], 35)
                self.assertEqual(set(rare_blk['marks'].keys()), set(d112rpw.RARE_MARKS))
                for m in d112rpw.RARE_MARKS:
                    m_blk = rare_blk['marks'][m]
                    self.assertIn(m_blk['mv81_best_mode'], {'0.50', 'oof'})
                    self.assertIn(m_blk['mv76_best_mode'], {'0.50', 'oof'})
                    self.assertEqual(len(m_blk['mv81_fold_thresholds']), plan81.folds)
                    self.assertEqual(len(m_blk['mv76_fold_thresholds']), plan76.folds)

                    m_docs, m_truth, mp_idx, mb_idx = [], [], [], []
                    for k_str in slice_entries:
                        doc, sec, sent_s = k_str.split('\t')
                        key = (doc, sec, int(sent_s))
                        g81, g76 = idx81[key], idx76[key]
                        if not plan81.eval_mask[g81]:
                            continue
                        t81, t76 = plan81.truth[m][g81], plan76.truth[m][g76]
                        if t81 is None or t76 is None:
                            continue
                        m_docs.append(doc)
                        m_truth.append(1 if t81 == 'yes' else 0)
                        mp_idx.append(g81)
                        mb_idx.append(g76)

                    y_arr = np.asarray(m_truth, dtype=np.int8)
                    f_arr = np.asarray([plan81.fold_of_doc[d] for d in m_docs], dtype=np.int64)
                    yes_i = plan81.head_classes[m].index('yes')
                    p_yes_81 = npz81[f'shared__{m}'][:, mp_idx, :].mean(axis=0)[:, yes_i]
                    p_yes_76 = npz76[f'shared__{m}'][:, mb_idx, :].mean(axis=0)[:, yes_i]
                    _, oof_81 = d112cal.nested_cv_calibrate(p_yes_81, y_arr, f_arr, n_folds=plan81.folds)
                    _, oof_76 = d112cal.nested_cv_calibrate(p_yes_76, y_arr, f_arr, n_folds=plan76.folds)

                    self.assertAlmostEqual(
                        m_blk['mv81_kappa_oof']['figure'],
                        d112cal.binary_kappa(oof_81, y_arr),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        m_blk['mv76_kappa_oof']['figure'],
                        d112cal.binary_kappa(oof_76, y_arr),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        m_blk['mv81_pr_auc']['figure'],
                        d112cal.average_precision_score(p_yes_81, y_arr),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        m_blk['mv76_pr_auc']['figure'],
                        d112cal.average_precision_score(p_yes_76, y_arr),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        m_blk['mv81_roc_auc'],
                        d112cal.roc_auc_score(p_yes_81, y_arr),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        m_blk['mv76_roc_auc'],
                        d112cal.roc_auc_score(p_yes_76, y_arr),
                        places=12,
                    )

            self.assertIn(
                cmp_res['verdict']['verdict'],
                {
                    'adopt_rare_pos_weights_for_5x',
                    'partial_gain_needs_more_positives',
                    'neutral_or_regressed_keep_unweighted',
                },
            )

    def test_evaluate_verdict_exhaustive_branches(self):
        # 1a. adopt_rare_pos_weights_for_5x via kappa_050 >= 0.60 & delta_best_ci_lo > 0.0
        pooled, rare = _make_verdict_inputs(
            rare_overrides={
                'scope_or_limitation': {
                    'kappa_050': 0.62,
                    'kappa_oof': 0.58,
                    'delta_best_ci': (0.05, 0.25),
                    'delta_oof_ci': (0.02, 0.20),
                    'delta_pr_auc_ci': (0.04, 0.22),
                },
            }
        )
        v_adopt_050 = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_adopt_050['verdict'], 'adopt_rare_pos_weights_for_5x')
        self.assertTrue(v_adopt_050['non_rare_safe'])
        self.assertTrue(v_adopt_050['any_rare_hits_bar'])

        # 1b. adopt_rare_pos_weights_for_5x via kappa_oof >= 0.60 & delta_best_ci_lo > 0.0 on boosted
        pooled, rare = _make_verdict_inputs(
            rare_overrides={
                'boosted': {
                    'kappa_050': 0.52,
                    'kappa_oof': 0.61,
                    'delta_best_ci': (0.03, 0.30),
                    'delta_oof_ci': (0.03, 0.30),
                    'delta_pr_auc_ci': (-0.01, 0.15),
                },
            }
        )
        v_adopt_oof = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_adopt_oof['verdict'], 'adopt_rare_pos_weights_for_5x')
        self.assertTrue(v_adopt_oof['non_rare_safe'])
        self.assertTrue(v_adopt_oof['any_rare_hits_bar'])

        # 2a. partial_gain_needs_more_positives via delta_oof_ci_lo > 0.0 (below 0.60 bar)
        pooled, rare = _make_verdict_inputs(
            rare_overrides={
                'scope_or_limitation': {
                    'kappa_050': 0.40,
                    'kappa_oof': 0.48,
                    'delta_best_ci': (0.02, 0.20),
                    'delta_oof_ci': (0.01, 0.18),
                    'delta_pr_auc_ci': (-0.01, 0.10),
                },
            }
        )
        v_partial_oof = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_partial_oof['verdict'], 'partial_gain_needs_more_positives')
        self.assertTrue(v_partial_oof['non_rare_safe'])
        self.assertFalse(v_partial_oof['any_rare_hits_bar'])
        self.assertTrue(v_partial_oof['any_rare_sig_gain'])

        # 2b. partial_gain_needs_more_positives via delta_pr_auc_ci_lo > 0.0 only
        pooled, rare = _make_verdict_inputs(
            rare_overrides={
                'boosted': {
                    'kappa_050': 0.20,
                    'kappa_oof': 0.32,
                    'delta_best_ci': (-0.02, 0.12),
                    'delta_oof_ci': (-0.02, 0.12),
                    'delta_pr_auc_ci': (0.02, 0.18),
                },
            }
        )
        v_partial_pr = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_partial_pr['verdict'], 'partial_gain_needs_more_positives')
        self.assertTrue(v_partial_pr['non_rare_safe'])
        self.assertFalse(v_partial_pr['any_rare_hits_bar'])
        self.assertTrue(v_partial_pr['any_rare_sig_gain'])

        # 3a. neutral_or_regressed_keep_unweighted: safe non-rare but no significant rare gain
        pooled, rare = _make_verdict_inputs()
        v_no_gain = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_no_gain['verdict'], 'neutral_or_regressed_keep_unweighted')
        self.assertTrue(v_no_gain['non_rare_safe'])
        self.assertFalse(v_no_gain['any_rare_hits_bar'])
        self.assertFalse(v_no_gain['any_rare_sig_gain'])

        # 3b. neutral_or_regressed_keep_unweighted: role regression (role_delta_ci_hi < -0.01) even if rare hits bar
        pooled, rare = _make_verdict_inputs(
            role_pooled=0.665,
            role_delta=-0.026,
            role_ci=(-0.040, -0.012),
            rare_overrides={
                'scope_or_limitation': {
                    'kappa_050': 0.65,
                    'kappa_oof': 0.66,
                    'delta_best_ci': (0.10, 0.30),
                    'delta_oof_ci': (0.10, 0.30),
                    'delta_pr_auc_ci': (0.10, 0.30),
                },
            },
        )
        v_role_reg = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_role_reg['verdict'], 'neutral_or_regressed_keep_unweighted')
        self.assertFalse(v_role_reg['non_rare_safe'])
        self.assertFalse(v_role_reg['role_safe'])

        # 3c. neutral_or_regressed_keep_unweighted: passing-mark kappa < 0.60
        pooled, rare = _make_verdict_inputs(
            mark_overrides={'hedged': (0.595, (-0.010, 0.005))},
            rare_overrides={
                'scope_or_limitation': {
                    'kappa_050': 0.65,
                    'kappa_oof': 0.66,
                    'delta_best_ci': (0.10, 0.30),
                    'delta_oof_ci': (0.10, 0.30),
                    'delta_pr_auc_ci': (0.10, 0.30),
                },
            },
        )
        v_mark_floor = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_mark_floor['verdict'], 'neutral_or_regressed_keep_unweighted')
        self.assertFalse(v_mark_floor['non_rare_safe'])
        self.assertIn('hedged', v_mark_floor['unsafe_passing_marks'])

        # 3d. neutral_or_regressed_keep_unweighted: passing-mark delta_ci_hi < -0.02
        pooled, rare = _make_verdict_inputs(
            mark_overrides={'comparative_or_contrastive': (0.650, (-0.045, -0.021))},
            rare_overrides={
                'scope_or_limitation': {
                    'kappa_050': 0.65,
                    'kappa_oof': 0.66,
                    'delta_best_ci': (0.10, 0.30),
                    'delta_oof_ci': (0.10, 0.30),
                    'delta_pr_auc_ci': (0.10, 0.30),
                },
            },
        )
        v_mark_drop = d112rpw.evaluate_verdict(pooled, rare)
        self.assertEqual(v_mark_drop['verdict'], 'neutral_or_regressed_keep_unweighted')
        self.assertFalse(v_mark_drop['non_rare_safe'])
        self.assertIn('comparative_or_contrastive', v_mark_drop['unsafe_passing_marks'])

    def test_shared_train_floor_refuses_below_060_and_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv81 = root / 'mv81'
            out_mv76 = root / 'mv76'
            common = dict(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112rpw.freeze(out=out_mv81, record_path=None, expected_mv76_data_sha256=None, **common)
            d112p3l.freeze(out=out_mv76, record_path=None, **common)

            plan81, sha81 = mtm._planned(out_mv81)
            plan76, sha76 = mtm._planned(out_mv76)
            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.70, seed=91)

            # Fail when one selected shared model has train agreement < 0.60
            _write_shared_fold_models_and_predictions(
                out_mv81,
                plan81,
                sha81,
                accuracy=0.90,
                seed=90,
                train_agreement=0.85,
                override_agreement=(0, 81001, 'boosted', 0.59),
            )
            with self.assertRaises(SystemExit) as ctx:
                d112rpw.compare(pooled_dir=out_mv81, mv76_dir=out_mv76, bootstrap_draws=40)
            self.assertIn('train_floor', str(ctx.exception).lower())

            # Fail when one selected shared model has train agreement None
            _write_shared_fold_models_and_predictions(
                out_mv81,
                plan81,
                sha81,
                accuracy=0.90,
                seed=90,
                train_agreement=0.85,
                override_agreement=(1, 81002, 'scope_or_limitation', None),
            )
            with self.assertRaises(SystemExit) as ctx2:
                d112rpw.compare(pooled_dir=out_mv81, mv76_dir=out_mv76, bootstrap_draws=40)
            self.assertIn('train_floor', str(ctx2.exception).lower())

    def test_negative_overlap_tamper_and_incomplete_predictions_refusals(self):
        # MV-33 doc overlap refusal
        with tempfile.TemporaryDirectory() as td:
            fx_ov = _make_synthetic_3x_fixture(Path(td), inject_mv33_overlap_doc=True)
            with self.assertRaises(SystemExit) as ctx:
                d112rpw.verify_inputs(
                    mv64_dir=fx_ov['mv64_dir'],
                    mv67_dir=fx_ov['mv67_dir'],
                    mv73_dir=fx_ov['mv73_dir'],
                    model_dir=fx_ov['model_dir'],
                    mv33_dir=fx_ov['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx_ov['mv64_hashes'],
                    expected_mv67_sha256=fx_ov['mv67_hashes'],
                    expected_mv73_sha256=fx_ov['mv73_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx_ov['model_hashes'],
                )
            self.assertIn('mv-33', str(ctx.exception).lower())

        # Tampered predictions_sha256 & incomplete predictions.json refusals
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv81 = root / 'mv81'
            out_mv76 = root / 'mv76'
            common = dict(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112rpw.freeze(out=out_mv81, record_path=None, expected_mv76_data_sha256=None, **common)
            d112p3l.freeze(out=out_mv76, record_path=None, **common)

            plan81, sha81 = mtm._planned(out_mv81)
            plan76, sha76 = mtm._planned(out_mv76)
            _write_shared_fold_models_and_predictions(out_mv81, plan81, sha81, accuracy=0.90, seed=95)
            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.70, seed=96)

            meta_path = out_mv76 / 'predictions.json'
            orig_meta = meta_path.read_text(encoding='utf-8')
            tampered = json.loads(orig_meta)
            tampered['predictions_sha256'] = '0' * 64
            meta_path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx_t:
                d112rpw.compare(pooled_dir=out_mv81, mv76_dir=out_mv76, bootstrap_draws=30)
            self.assertIn('predictions.json', str(ctx_t.exception).lower())

            incomplete = json.loads(orig_meta)
            incomplete['complete'] = False
            meta_path.write_text(json.dumps(incomplete), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx_i:
                d112rpw.compare(pooled_dir=out_mv81, mv76_dir=out_mv76, bootstrap_draws=30)
            self.assertIn('complete', str(ctx_i.exception).lower())

    def test_cli_freeze_and_compare_forward_arguments(self):
        fake_freeze = {'row': 'MV-81', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112rpw, 'freeze', return_value=fake_freeze) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112rpw.main(['freeze', '--out', '/tmp/mv81-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv64_dir=d112rpw.MV64_DIR,
            mv67_dir=d112rpw.MV67_DIR,
            mv73_dir=d112rpw.MV73_DIR,
            out=Path('/tmp/mv81-cli-smoke'),
            record_path=d112rpw.RECORD,
            model_dir=d112rpw.MODERNBERT_LARGE_DIR,
            mv33_dir=d112rpw.MV33_DIR,
            mv69_table_compat_path=d112rpw.MV69_DIR / 'table_compat.jsonl',
            mv74_table_compat_path=d112rpw.MV74_DIR / 'table_compat.jsonl',
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_freeze)

        fake_cmp = {'row': 'MV-81', 'comparisons': {}}
        buf2 = io.StringIO()
        with mock.patch.object(d112rpw, 'compare', return_value=fake_cmp) as m_cmp:
            with contextlib.redirect_stdout(buf2):
                rc2 = d112rpw.main([
                    'compare',
                    '--out', '/tmp/mv81-cli-smoke',
                    '--mv76-dir', '/tmp/mv76-cli-smoke',
                    '--write', '/tmp/mv81-cmp.json',
                ])
        self.assertEqual(rc2, 0)
        m_cmp.assert_called_once_with(
            pooled_dir=Path('/tmp/mv81-cli-smoke'),
            mv76_dir=Path('/tmp/mv76-cli-smoke'),
            bootstrap_draws=2000,
            out_path=Path('/tmp/mv81-cmp.json'),
        )
        self.assertEqual(json.loads(buf2.getvalue()), fake_cmp)

    def test_load_archived_plan_allows_prior_code_hash_and_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv81 = root / 'mv81'
            out_mv76 = root / 'mv76'
            common = dict(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112rpw.freeze(out=out_mv81, record_path=None, expected_mv76_data_sha256=None, **common)
            d112p3l.freeze(out=out_mv76, record_path=None, **common)

            plan81, sha81 = mtm._planned(out_mv81)
            plan76_orig, _ = mtm._planned(out_mv76)
            _write_shared_fold_models_and_predictions(
                out_mv81, plan81, sha81, accuracy=0.92, seed=821, train_agreement=0.88
            )

            # Simulate archived mv76-r313/plan.json created before PR #1525 changed move_tagger_multi.py
            mv76_plan_path = out_mv76 / 'plan.json'
            orig_mv76_plan_bytes = mv76_plan_path.read_bytes()
            archived_snap = json.loads(orig_mv76_plan_bytes.decode('utf-8'))
            archived_snap['code_sha256']['move_tagger_multi.py'] = 'a' * 64
            mv76_plan_path.write_text(json.dumps(archived_snap, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            archived_plan_sha = hashlib.sha256(mv76_plan_path.read_bytes()).hexdigest()

            _write_predictions_pair(out_mv76, plan76_orig, archived_plan_sha, accuracy=0.68, seed=822)

            # Strict mtm._planned refuses the archived MV-76 plan because code_sha256 differs
            with self.assertRaises(SystemExit) as ctx_strict:
                mtm._planned(out_mv76)
            self.assertIn('code has changed', str(ctx_strict.exception).lower())

            # _load_archived_plan accepts the archived MV-76 plan and compare() succeeds cleanly
            rebuilt76, loaded_sha = d112rpw._load_archived_plan(out_mv76, 'mv76')
            self.assertEqual(loaded_sha, archived_plan_sha)
            self.assertEqual(rebuilt76.folds, plan76_orig.folds)

            cmp_res = d112rpw.compare(pooled_dir=out_mv81, mv76_dir=out_mv76, bootstrap_draws=40)
            self.assertEqual(cmp_res['plan_sha256']['mv76'], archived_plan_sha)
            self.assertEqual(cmp_res['plan_sha256']['mv81'], sha81)

            # Strict mtm._planned must still be enforced for MV-81 itself
            mv81_plan_path = out_mv81 / 'plan.json'
            orig_mv81_plan_bytes = mv81_plan_path.read_bytes()
            try:
                stale_mv81 = json.loads(orig_mv81_plan_bytes.decode('utf-8'))
                stale_mv81['code_sha256']['move_tagger_multi.py'] = 'b' * 64
                mv81_plan_path.write_text(json.dumps(stale_mv81, indent=2, sort_keys=True) + '\n', encoding='utf-8')
                with self.assertRaises(SystemExit) as ctx_mv81:
                    d112rpw.compare(pooled_dir=out_mv81, mv76_dir=out_mv76, bootstrap_draws=40)
                self.assertIn('code has changed', str(ctx_mv81.exception).lower())
            finally:
                mv81_plan_path.write_bytes(orig_mv81_plan_bytes)

            # Negative tamper 1: modified files_sha256
            bad_files = json.loads(json.dumps(archived_snap))
            bad_files['files_sha256']['table'] = '0' * 64
            mv76_plan_path.write_text(json.dumps(bad_files, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112rpw._load_archived_plan(out_mv76, 'mv76')

            # Negative tamper 2: modified snapshot field (targets_sha256)
            bad_snap = json.loads(json.dumps(archived_snap))
            bad_snap['targets_sha256'] = 'f' * 64
            mv76_plan_path.write_text(json.dumps(bad_snap, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112rpw._load_archived_plan(out_mv76, 'mv76')

            # Negative tamper 3: malformed code_sha256 (empty, non-dict, non-hex/short)
            for bad_code in ({}, ['not-a-dict'], {'move_tagger_multi.py': 'short'}, {'move_tagger_multi.py': 'z' * 64}):
                bad_c = json.loads(json.dumps(archived_snap))
                bad_c['code_sha256'] = bad_code
                mv76_plan_path.write_text(json.dumps(bad_c, indent=2, sort_keys=True) + '\n', encoding='utf-8')
                with self.assertRaises(SystemExit):
                    d112rpw._load_archived_plan(out_mv76, 'mv76')

            # Negative tamper 4: missing plan.json
            mv76_plan_path.unlink()
            with self.assertRaises(SystemExit):
                d112rpw._load_archived_plan(out_mv76, 'mv76')

    def test_rare_marks_delta_best_fixed_operating_point_eliminates_convex_upward_bias(self):
        # 24 docs x 20 sents = 480 sents, 4 positives + 16 negatives per doc.
        # Full-sample kappas: pk0_full == pko_full == bko_full (exact 0.0 true gain),
        # while bk0_full == 0.0 < bko_full.
        # Even docs: p_pred_050 is perfect (4 TP, 0 FP), p_pred_oof has 2 TP, 2 FP.
        # Odd docs:  p_pred_050 has 2 TP, 2 FP, p_pred_oof is perfect (4 TP, 0 FP).
        # Baseline b_pred_oof has 3 TP, 1 FP on every doc.
        # Per-draw max(pk0, pko) - max(bk0, bko) would force delta_best >= 0 on every draw;
        # fixed full-sample operating points yield delta_best == 0.0 and delta_best_ci_lo < 0.0.
        n_docs = 24
        sents_per_doc = 20
        n_total = n_docs * sents_per_doc

        sections = []
        slice_entries = {}
        fold_of_doc = {}
        truth_labels = []
        p_prob_050_yes = np.zeros(n_total, dtype=np.float64)
        b_prob_050_yes = np.full(n_total, 0.1, dtype=np.float64)  # b_pred_050 all 0 -> kappa 0.0
        p_oof_pred = np.zeros(n_total, dtype=np.int8)
        b_oof_pred = np.zeros(n_total, dtype=np.int8)

        idx = 0
        for d in range(n_docs):
            doc = f'doc_{d:02d}'
            sec = 's0'
            fold_of_doc[doc] = d % 5
            start = idx
            for s in range(sents_per_doc):
                slice_entries[f'{doc}\t{sec}\t{s}'] = 'mv67'
                is_pos = s < 4
                truth_labels.append('yes' if is_pos else 'no')

                # Baseline OOF: 3 TP (s in 0..2), 1 FP (s == 4)
                b_oof_pred[idx] = 1 if (s in (0, 1, 2, 4)) else 0

                if d % 2 == 0:
                    # Even doc: 0.50 is perfect (0..3), OOF has 2 TP (0,1) + 2 FP (4,5)
                    p_prob_050_yes[idx] = 0.9 if s < 4 else 0.1
                    p_oof_pred[idx] = 1 if s in (0, 1, 4, 5) else 0
                else:
                    # Odd doc: 0.50 has 2 TP (0,1) + 2 FP (4,5), OOF is perfect (0..3)
                    p_prob_050_yes[idx] = 0.9 if s in (0, 1, 4, 5) else 0.1
                    p_oof_pred[idx] = 1 if s < 4 else 0
                idx += 1
            sections.append({'doc': doc, 'section': sec, 'start': start, 'sentences': sents_per_doc})

        plan = SimpleNamespace(
            sections=sections,
            eval_mask=[True] * n_total,
            fold_of_doc=fold_of_doc,
            folds=5,
            head_classes={m: ['no', 'yes'] for m in d112rpw.RARE_MARKS},
            truth={m: list(truth_labels) for m in d112rpw.RARE_MARKS},
        )

        p_arr = np.stack([1.0 - p_prob_050_yes, p_prob_050_yes], axis=-1)[None, :, :]
        b_arr = np.stack([1.0 - b_prob_050_yes, b_prob_050_yes], axis=-1)[None, :, :]
        pooled_npz = {f'shared__{m}': p_arr for m in d112rpw.RARE_MARKS}
        mv76_npz = {f'shared__{m}': b_arr for m in d112rpw.RARE_MARKS}

        fake_t = [0.5] * 5
        call_count = {'n': 0}

        def _fake_nested_cv(probs, y_true, fold_arr, n_folds=5, grid=None):
            # Called in pairs per mark: first MV-81, then MV-76
            i = call_count['n']
            call_count['n'] += 1
            return (fake_t, p_oof_pred.copy() if i % 2 == 0 else b_oof_pred.copy())

        with mock.patch.object(d112cal, 'nested_cv_calibrate', side_effect=_fake_nested_cv):
            res = d112rpw._compare_rare_marks_calibrated(
                pooled_plan=plan,
                pooled_npz=pooled_npz,
                mv76_plan=plan,
                mv76_npz=mv76_npz,
                slice_entries=slice_entries,
                bootstrap_draws=400,
                bootstrap_seed=81100,
            )

        for mark in d112rpw.RARE_MARKS:
            m_blk = res['marks'][mark]
            self.assertAlmostEqual(m_blk['delta_best']['figure'], 0.0, places=12)
            # Fixed operating point must preserve the negative tail (no convex upward bias)
            self.assertLess(m_blk['delta_best']['interval'][0], 0.0)
            self.assertGreater(m_blk['delta_best']['interval'][1], 0.0)
            self.assertEqual(m_blk['mv81_best_mode'], '0.50')
            self.assertEqual(m_blk['mv76_best_mode'], 'oof')


if __name__ == '__main__':
    unittest.main()
