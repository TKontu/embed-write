"""Tests-first unit suite for MV-88 Step 1 (experiments/d112_pooled_5x_base_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic 4-batch fixtures (MV-64 + MV-67 + MV-73 + MV-78 + MV-82 + MV-33 + ModernBERT-base)
carrying distinct private sentinel strings and non-eval context sentences (n_sents > eval_sentences)
to verify:
- ModernBERT-base path/revision/SHA-256 pinning (8949b909...), evidence-settled 5x recipe:
  lr=1e-4, epochs=24, warmup_share=0.1, sections_per_update=1, weight_decay=0.01,
  betas=[0.9, 0.999], epsilon=1e-8, clip_grad_norm=1.0, dropout=0.1,
  mark_pos_weights={'boosted': 10.0} ONLY (scope_or_limitation NOT in mark_pos_weights),
  loss_weights={'role': 1.0, each of 9 marks: 1/9} (1:1, sum 2.0), arms=['shared'],
  include_heading_and_para_marks=False, max_replacements=3,
  fresh disjoint seeds 88001..88006 & bootstrap seeds 88100..88400;
- Synthetic 4-batch pooling (mv64 + mv67 + mv73 + mv78): exact byte-for-byte dataset parity check
  against a reference mv84 compat directory (and fail-closed SystemExit on any mismatch),
  exact zero pairwise sentence-key overlap across all 6 pairs, verbatim fold preservation,
  strictly 7 private freeze files + preregistration JSON with 0 fits, 0 requests, $0.00 USD,
  zero private token leaks;
- End-to-end synthetic compare() covering all 5 required comparison blocks
  (mv75_3x_subset_vs_mv75, mv75_3x_subset_vs_mv76, mv67_subset_scaling_curve [vs mv69/mv74/mv75/mv76],
  mv78_subset_vs_mv82 [vs_mv82_mv75 + vs_mv82_mv76], pooled_5x_full_calibration),
  optional --mv84-dir diagnostic block (mv84_5x_large_parity present when provided, omitted when absent),
  shared_train_floor >= 0.60 pass & < 0.60 refusal, and fixed full-sample operating points
  (zero per-draw max() convex bias);
- Exhaustive evaluate_verdicts coverage across every branch of BOTH scaling_verdict
  (base_scales_beyond_3x, base_matches_3x_with_rare_or_calibrated_gain, base_no_gain_over_3x_or_regressed)
  and fast_vs_3x_large_verdict (base_5x_matches_or_beats_large_3x,
  base_5x_narrows_but_trails_large_3x, large_3x_still_beats_base_5x) including regression & boundaries;
- CLI freeze and compare argument forwarding (including optional --mv84-dir).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_mv78_external_eval as d112ext
from experiments import d112_pooled_3x_large_rare_posweight_rehearsal as d112rpw
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_large_role2x_rehearsal as d112r2x
from experiments import d112_pooled_3x_marks_rehearsal as d112p3m
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_5x_base_rehearsal as d112p5b
from experiments import d112_pooled_5x_large_rehearsal as d112p5l
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112w3
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from tests.test_d112_pooled_3x_large_role2x_rehearsal import (
    _write_shared_fold_models_and_predictions,
)
from tests.test_d112_pooled_5x_large_rehearsal import _make_synthetic_5x_fixture


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_verdict_inputs(
    *,
    train_floor_ok: bool = True,
    role_delta_vs_mv75: float = 0.015,
    role_ci_vs_mv75: tuple[float, float] = (-0.005, 0.035),
    mark_overrides_vs_mv75: dict[str, tuple[float, tuple[float, float]]] | None = None,
    rare_pr_auc_ci_vs_mv75: dict[str, tuple[float, float]] | None = None,
    role_delta_vs_mv76: float = -0.010,
    role_ci_vs_mv76: tuple[float, float] = (-0.030, 0.010),
    mark_overrides_vs_mv76: dict[str, tuple[float, tuple[float, float]]] | None = None,
    mv78_role_ci_vs_mv82_mv75: tuple[float, float] = (-0.010, 0.030),
    full_5x_oof_vs_050_ci: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """Build synthetic compare blocks for exhaustive MV-88 evaluate_verdicts testing."""
    metrics_75: dict[str, dict] = {
        'shared__role': {
            'pooled': {'figure': 0.65 + role_delta_vs_mv75, 'interval': [0.61, 0.70]},
            'baseline': {'figure': 0.65, 'interval': [0.61, 0.69]},
            'delta': {'figure': role_delta_vs_mv75, 'interval': [role_ci_vs_mv75[0], role_ci_vs_mv75[1]]},
        },
    }
    ov75 = mark_overrides_vs_mv75 or {}
    for m in d112p5b.D112_V3_MARKS:
        if m in ov75:
            m_k, m_ci = ov75[m]
        elif m in d112p5b.PASSING_MARKS:
            m_k, m_ci = 0.75, (-0.010, 0.015)
        else:
            m_k, m_ci = 0.35, (-0.020, 0.040)
        metrics_75[f'shared__{m}'] = {
            'pooled': {'figure': m_k, 'interval': [m_k - 0.03, m_k + 0.03]},
            'baseline': {'figure': m_k, 'interval': [m_k - 0.03, m_k + 0.03]},
            'delta': {'figure': 0.5 * (m_ci[0] + m_ci[1]), 'interval': [m_ci[0], m_ci[1]]},
        }

    rare_ov75 = rare_pr_auc_ci_vs_mv75 or {}
    rare_marks_75: dict[str, dict] = {}
    for m in d112p5b.RARE_MARKS:
        pr_ci = rare_ov75.get(m, (-0.020, 0.050))
        rare_marks_75[m] = {
            'delta_pr_auc': {'figure': 0.5 * (pr_ci[0] + pr_ci[1]), 'interval': [pr_ci[0], pr_ci[1]]},
        }

    metrics_76: dict[str, dict] = {
        'shared__role': {
            'pooled': {'figure': 0.70 + role_delta_vs_mv76, 'interval': [0.65, 0.73]},
            'baseline': {'figure': 0.70, 'interval': [0.66, 0.74]},
            'delta': {'figure': role_delta_vs_mv76, 'interval': [role_ci_vs_mv76[0], role_ci_vs_mv76[1]]},
        },
    }
    ov76 = mark_overrides_vs_mv76 or {}
    for m in d112p5b.D112_V3_MARKS:
        if m in ov76:
            m_k, m_ci = ov76[m]
        elif m in d112p5b.PASSING_MARKS:
            m_k, m_ci = 0.75, (-0.015, 0.015)
        else:
            m_k, m_ci = 0.35, (-0.025, 0.035)
        metrics_76[f'shared__{m}'] = {
            'pooled': {'figure': m_k, 'interval': [m_k - 0.03, m_k + 0.03]},
            'baseline': {'figure': m_k, 'interval': [m_k - 0.03, m_k + 0.03]},
            'delta': {'figure': 0.5 * (m_ci[0] + m_ci[1]), 'interval': [m_ci[0], m_ci[1]]},
        }

    mv78_block = {
        'vs_mv82_mv75': {
            'metrics': {
                'shared__role': {
                    'pooled': {'figure': 0.68, 'interval': [0.64, 0.72]},
                    'baseline': {'figure': 0.65, 'interval': [0.61, 0.69]},
                    'delta': {
                        'figure': 0.5 * (mv78_role_ci_vs_mv82_mv75[0] + mv78_role_ci_vs_mv82_mv75[1]),
                        'interval': [mv78_role_ci_vs_mv82_mv75[0], mv78_role_ci_vs_mv82_mv75[1]],
                    },
                },
            },
        },
        'vs_mv82_mv76': {
            'metrics': {
                'shared__role': {
                    'pooled': {'figure': 0.68, 'interval': [0.64, 0.72]},
                    'baseline': {'figure': 0.72, 'interval': [0.68, 0.76]},
                    'delta': {'figure': -0.04, 'interval': [-0.07, -0.01]},
                },
            },
        },
    }

    cal_ov = full_5x_oof_vs_050_ci or {}
    cal_marks: dict[str, dict] = {}
    for m in d112p5b.D112_V3_MARKS:
        c_ci = cal_ov.get(m, (-0.015, 0.015))
        cal_marks[m] = {
            'delta_oof_vs_050': {'figure': 0.5 * (c_ci[0] + c_ci[1]), 'interval': [c_ci[0], c_ci[1]]},
        }

    return {
        'shared_train_floor': {'ok': train_floor_ok, 'bar': 0.60, 'failures': []},
        'mv75_3x_subset_vs_mv75': {
            'shared_heads': {'metrics': metrics_75},
            'rare_marks_calibrated': {'marks': rare_marks_75},
        },
        'mv75_3x_subset_vs_mv76': {
            'shared_heads': {'metrics': metrics_76},
            'rare_marks_calibrated': {'marks': rare_marks_75},
        },
        'mv78_subset_vs_mv82': mv78_block,
        'pooled_5x_full_calibration': {'marks': cal_marks},
    }


class D112Pooled5xBaseRehearsalTests(unittest.TestCase):
    def test_build_config_settled_5x_base_recipe_and_fresh_disjoint_seeds(self):
        self.assertEqual(d112p5b.ROW, 'MV-88')
        self.assertEqual(d112p5b.GATE, 'd112_pooled_5x_base_rehearsal')
        self.assertEqual(d112p5b.OUT, Path('/work/embed-write/output/moves/mv88-r313'))
        self.assertEqual(d112p5b.MODERNBERT_BASE_REVISION, '8949b909ec900327062f0ebf497f51aef5e6f0c8')
        self.assertEqual(d112p5b.MODERNBERT_BASE_DIR, d112p3.MODERNBERT_DIR)
        self.assertEqual(d112p5b.MODERNBERT_BASE_SHA256, d112p3.MODERNBERT_SHA256)
        self.assertEqual(d112p5b.MV88_MARK_POS_WEIGHTS, {'boosted': 10.0})
        self.assertNotIn('scope_or_limitation', d112p5b.MV88_MARK_POS_WEIGHTS)
        self.assertEqual(d112p5b.ARMS, ['shared'])
        self.assertEqual(d112p5b.SELECTED_LR, 1e-4)
        self.assertEqual(d112p5b.EPOCHS, 24)
        self.assertFalse(d112p5b.INCLUDE_HEADING_AND_PARA_MARKS)
        self.assertEqual(d112p5b.BASE_SEEDS, [88001, 88002, 88003])
        self.assertEqual(d112p5b.REPLACEMENT_SEEDS, [88004, 88005, 88006])
        self.assertEqual(
            d112p5b.STALL_RULE,
            {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
        )
        self.assertEqual(
            d112p5b.SUBSET_BOOTSTRAP_SEEDS,
            {
                'mv75_3x': 88100,
                'pooled_5x': 88100,
                'mv67_subset': 88200,
                'mv78_subset': 88300,
                'pooled_5x_calibration': 88400,
            },
        )

        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_5x_fixture(Path(td))
            cfg = d112p5b.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg, fx['mark_names'])

            lw = validated['heads']['loss_weights']
            self.assertEqual(lw['role'], 1.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 9.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 2.0, places=12)

            self.assertEqual(validated['heads']['mark_pos_weights'], {'boosted': 10.0})
            self.assertNotIn('scope_or_limitation', validated['heads']['mark_pos_weights'])
            self.assertEqual(validated['arms'], ['shared'])
            self.assertFalse(validated['input']['include_heading_and_para_marks'])
            self.assertEqual(validated['encoder']['attention'], 'sdpa')
            self.assertEqual(validated['encoder']['precision'], 'bf16')
            self.assertEqual(validated['training']['learning_rate'], 1e-4)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            self.assertEqual(validated['training']['sections_per_update'], 1)
            self.assertEqual(validated['training']['weight_decay'], 0.01)
            self.assertEqual(validated['training']['betas'], [0.9, 0.999])
            self.assertEqual(validated['training']['epsilon'], 1e-8)
            self.assertEqual(validated['training']['clip_grad_norm'], 1.0)
            self.assertEqual(validated['training']['dropout'], 0.1)
            self.assertEqual(validated['training']['seeds'], [88001, 88002, 88003])
            self.assertEqual(validated['training']['replacement_seeds'], [88004, 88005, 88006])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 88100)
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
                | set(d112rpw.BASE_SEEDS) | set(d112rpw.REPLACEMENT_SEEDS)
                | set(d112rpw.SUBSET_BOOTSTRAP_SEEDS.values())
                | set(d112p5l.BASE_SEEDS) | set(d112p5l.REPLACEMENT_SEEDS)
                | set(d112p5l.SUBSET_BOOTSTRAP_SEEDS.values())
                | {
                    d112ext.MV75_BOOTSTRAP_SEED,
                    d112ext.MV76_BOOTSTRAP_SEED,
                    d112ext.SCALING_BOOTSTRAP_SEED,
                    d112ext.THRESHOLD_BOOTSTRAP_SEED,
                }
            )
            mv88_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | set(d112p5b.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            self.assertTrue(prior_seeds.isdisjoint(mv88_seeds))

    def test_synthetic_4batch_pooling_mv84_parity_and_mismatch_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_5x_fixture(root)
            out_mv84 = root / 'mv84-ref'
            out_mv88 = root / 'mv88'
            rec_path = root / 'prereg_mv88.json'

            # Produce reference MV-84 compat artifacts on the same 4 synthetic batches
            d112p5l.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                out=out_mv84,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv78_sha256=fx['mv78_hashes'],
                expected_mv82_compat_sha256=fx['mv82_compat_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            mv84_plan = json.loads((out_mv84 / 'plan.json').read_text(encoding='utf-8'))

            summary = d112p5b.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv84_compat_dir=out_mv84,
                out=out_mv88,
                record_path=rec_path,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv78_sha256=fx['mv78_hashes'],
                expected_mv82_compat_sha256=fx['mv82_compat_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_mv84_compat_sha256=None,
                expected_token_ids_sha256=mv84_plan['token_ids_sha256'],
                expected_targets_sha256=mv84_plan['targets_sha256'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            expected_files = {
                'sections_compat.jsonl',
                'report_compat.json',
                'table_compat.jsonl',
                'slice_map.json',
                'config.json',
                'plan.json',
                'freeze.json',
            }
            self.assertEqual({p.name for p in out_mv88.iterdir()}, expected_files)
            self.assertTrue(rec_path.is_file())
            self.assertEqual(summary['fits_run'], 0)
            self.assertEqual(summary['requests_sent'], 0)
            self.assertEqual(summary['cloud_spend_usd'], 0.0)
            self.assertEqual(summary['mark_pos_weights'], {'boosted': 10.0})
            self.assertTrue(summary['mv84_dataset_parity']['all_four_byte_identical'])

            # Byte-for-byte SHA-256 identity against reference MV-84 compat directory
            for rel in ('sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl', 'slice_map.json'):
                self.assertEqual(_sha256_file(out_mv88 / rel), _sha256_file(out_mv84 / rel))

            # Zero pairwise overlap across all 6 pairs & verbatim fold preservation
            self.assertEqual(summary['pooling']['sentence_key_overlap'], 0)
            self.assertEqual(
                summary['pooling']['sentence_key_overlap_by_pair'],
                {'64_67': 0, '64_73': 0, '64_78': 0, '67_73': 0, '67_78': 0, '73_78': 0},
            )
            self.assertEqual(summary['pooling']['mv33_docs_overlap'], 0)
            self.assertEqual(summary['pooling']['document_fold_leakage'], 0)

            tbl_rows = [
                json.loads(line)
                for line in (out_mv88 / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            for r in tbl_rows:
                self.assertEqual(r['fold'], fx['fold_of_doc'][r['doc']])

            # Zero private sentinel leaks
            rec_text = rec_path.read_text(encoding='utf-8')
            self.assertNotIn('MV78_SECRET_', rec_text)
            self.assertNotIn('MV78_HEADING_SECRET_', rec_text)

            # Negative: tamper reference mv84 compat file -> freeze must refuse fail-closed with SystemExit
            bad_mv84 = root / 'mv84-tampered'
            bad_mv84.mkdir(parents=True, exist_ok=True)
            for rel in ('sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl', 'slice_map.json'):
                (bad_mv84 / rel).write_bytes((out_mv84 / rel).read_bytes())
            (bad_mv84 / 'slice_map.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112p5b.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv84_compat_dir=bad_mv84,
                    out=root / 'mv88-bad-parity',
                    record_path=None,
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv69_table_compat_path=None,
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=fx['mv73_hashes'],
                    expected_mv78_sha256=fx['mv78_hashes'],
                    expected_mv82_compat_sha256=fx['mv82_compat_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_mv84_compat_sha256=None,
                    expected_token_ids_sha256=None,
                    expected_targets_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )

    def test_compare_end_to_end_five_required_plus_optional_mv84_train_floor_and_fixed_modes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_5x_fixture(root)

            out_mv88 = root / 'mv88'
            out_mv84 = root / 'mv84'
            out_mv76 = root / 'mv76'
            out_mv75 = root / 'mv75'
            out_mv74 = root / 'mv74'
            out_mv69 = root / 'mv69'

            d112p5l.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                out=out_mv84,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv78_sha256=fx['mv78_hashes'],
                expected_mv82_compat_sha256=fx['mv82_compat_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112p5b.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv84_compat_dir=out_mv84,
                out=out_mv88,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv78_sha256=fx['mv78_hashes'],
                expected_mv82_compat_sha256=fx['mv82_compat_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_mv84_compat_sha256=None,
                expected_token_ids_sha256=None,
                expected_targets_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            common_3x = dict(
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
            d112p3l.freeze(out=out_mv76, record_path=None, **common_3x)
            d112p3.freeze(out=out_mv75, record_path=None, **common_3x)
            d112p.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                out=out_mv74,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112v3.freeze(
                mv67_dir=fx['mv67_dir'],
                out=out_mv69,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            # Simulate older archived code_sha256 on mv69/mv74/mv75/mv76/mv84
            for d in (out_mv69, out_mv74, out_mv75, out_mv76, out_mv84):
                pp = d / 'plan.json'
                po = json.loads(pp.read_text(encoding='utf-8'))
                po['code_sha256'] = {'move_tagger_multi.py': 'b' * 64}
                pp.write_text(json.dumps(po, indent=2), encoding='utf-8')

            plan88, sha88 = mtm._planned(out_mv88)
            _write_shared_fold_models_and_predictions(out_mv88, plan88, sha88, accuracy=0.87, seed=8801)
            for idx, d in enumerate((out_mv69, out_mv74, out_mv75, out_mv76), start=1):
                pl, sh = d112p5l._load_archived_plan(d, d.name)
                _write_shared_fold_models_and_predictions(d, pl, sh, accuracy=0.72 + 0.03 * idx, seed=8900 + idx)

            # Write synthetic MV-82 score_meta.json + mv75_predictions.npz + mv76_predictions.npz
            mv82_dir = fx['mv82_dir']
            mv82_tbl = [
                json.loads(line)
                for line in (mv82_dir / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            n82 = len(mv82_tbl)
            for fname, acc, rseed in (
                ('mv75_predictions.npz', 0.74, 8895),
                ('mv76_predictions.npz', 0.80, 8896),
            ):
                rng = np.random.default_rng(rseed)
                npz_d: dict[str, np.ndarray] = {}
                for head in plan88.active_heads:
                    classes = plan88.head_classes[head]
                    arr = np.full((3, n82, len(classes)), 0.1 / max(1, len(classes) - 1), dtype=np.float64)
                    for i, row in enumerate(mv82_tbl):
                        truth = row['agreed_role'] if head == 'role' else row['agreed_marks'][head]
                        c_idx = (
                            classes.index(truth)
                            if (truth in classes and rng.random() < acc)
                            else int(rng.integers(0, len(classes)))
                        )
                        arr[:, i, :] = 0.05 / max(1, len(classes) - 1)
                        arr[:, i, c_idx] = 0.95
                    npz_d[f'shared__{head}'] = arr
                np.savez(mv82_dir / fname, **npz_d)

            score_meta = {
                'row': 'MV-82',
                'complete': True,
                'freeze_sha256': _sha256_file(mv82_dir / 'freeze.json'),
                'mv75_predictions_sha256': _sha256_file(mv82_dir / 'mv75_predictions.npz'),
                'mv76_predictions_sha256': _sha256_file(mv82_dir / 'mv76_predictions.npz'),
                'n_eval_sentences': n82,
            }
            (mv82_dir / 'score_meta.json').write_text(json.dumps(score_meta, indent=2), encoding='utf-8')

            # 1. Without --mv84-dir (and when mv84 has no predictions.json): mv84_5x_large_parity omitted
            out_cmp = root / 'compare.json'
            res = d112p5b.compare(
                pooled_dir=out_mv88,
                mv75_dir=out_mv75,
                mv76_dir=out_mv76,
                mv74_dir=out_mv74,
                mv69_dir=out_mv69,
                mv82_dir=mv82_dir,
                mv84_dir=None,
                bootstrap_draws=40,
                out_path=out_cmp,
            )
            self.assertTrue(out_cmp.is_file())
            self.assertTrue(res['shared_train_floor']['ok'])
            self.assertEqual(res['shared_train_floor']['checked_head_slots'], 150)

            cmps = res['comparisons']
            required_blocks = {
                'mv75_3x_subset_vs_mv75',
                'mv75_3x_subset_vs_mv76',
                'mv67_subset_scaling_curve',
                'mv78_subset_vs_mv82',
                'pooled_5x_full_calibration',
            }
            self.assertEqual(set(cmps.keys()), required_blocks)
            self.assertNotIn('mv84_5x_large_parity', cmps)

            # Check rare_marks_calibrated fixed operating point (zero per-draw max() bias) on both mv75 and mv76
            for bname in ('mv75_3x_subset_vs_mv75', 'mv75_3x_subset_vs_mv76'):
                blk = cmps[bname]
                self.assertIn('shared__role', blk['shared_heads']['metrics'])
                self.assertEqual(set(blk['rare_marks_calibrated']['marks'].keys()), set(d112p5b.RARE_MARKS))
                for rm in d112p5b.RARE_MARKS:
                    rm_blk = blk['rare_marks_calibrated']['marks'][rm]
                    self.assertIn(rm_blk['mv88_best_mode'], ('0.50', 'oof'))
                    self.assertIn(rm_blk['baseline_best_mode'], ('0.50', 'oof'))
                    p_fig = (
                        rm_blk['mv88_kappa_050']['figure']
                        if rm_blk['mv88_best_mode'] == '0.50'
                        else rm_blk['mv88_kappa_oof']['figure']
                    )
                    b_fig = (
                        rm_blk['baseline_kappa_050']['figure']
                        if rm_blk['baseline_best_mode'] == '0.50'
                        else rm_blk['baseline_kappa_oof']['figure']
                    )
                    self.assertAlmostEqual(rm_blk['delta_best']['figure'], p_fig - b_fig, places=12)

            # Check mv67_subset_scaling_curve has all 4 baselines
            self.assertEqual(
                set(cmps['mv67_subset_scaling_curve'].keys()),
                {'vs_mv69', 'vs_mv74', 'vs_mv75', 'vs_mv76'},
            )

            # Check mv78_subset_vs_mv82 has BOTH vs_mv82_mv75 and vs_mv82_mv76 with all 10 heads
            self.assertEqual(set(cmps['mv78_subset_vs_mv82'].keys()), {'vs_mv82_mv75', 'vs_mv82_mv76'})
            for sub_k in ('vs_mv82_mv75', 'vs_mv82_mv76'):
                self.assertEqual(len(cmps['mv78_subset_vs_mv82'][sub_k]['metrics']), 10)
                self.assertTrue(cmps['mv78_subset_vs_mv82'][sub_k]['folds_identical'])

            # Check pooled_5x_full_calibration
            cal_blk = cmps['pooled_5x_full_calibration']
            self.assertIn('shared__role', cal_blk)
            self.assertEqual(set(cal_blk['marks'].keys()), set(d112p5b.D112_V3_MARKS))
            for m in d112p5b.D112_V3_MARKS:
                mb = cal_blk['marks'][m]
                self.assertEqual(len(mb['fold_thresholds']), 5)
                self.assertIn('delta_oof_vs_050', mb)
                for tf_key in ('pr_auc', 'roc_auc', 'brier', 'ece_10'):
                    self.assertIn(tf_key, mb['threshold_free'])

            # Check both verdicts are valid exhaustive outcomes
            self.assertIn(
                res['verdict']['scaling_verdict'],
                (
                    'base_scales_beyond_3x',
                    'base_matches_3x_with_rare_or_calibrated_gain',
                    'base_no_gain_over_3x_or_regressed',
                ),
            )
            self.assertIn(
                res['verdict']['fast_vs_3x_large_verdict'],
                (
                    'base_5x_matches_or_beats_large_3x',
                    'base_5x_narrows_but_trails_large_3x',
                    'large_3x_still_beats_base_5x',
                ),
            )

            # 2. When --mv84-dir is passed WITHOUT predictions.json yet -> still omitted cleanly
            res_pending_84 = d112p5b.compare(
                pooled_dir=out_mv88,
                mv75_dir=out_mv75,
                mv76_dir=out_mv76,
                mv74_dir=out_mv74,
                mv69_dir=out_mv69,
                mv82_dir=mv82_dir,
                mv84_dir=out_mv84,
                bootstrap_draws=40,
            )
            self.assertNotIn('mv84_5x_large_parity', res_pending_84['comparisons'])

            # 3. When --mv84-dir is passed WITH valid predictions.json -> mv84_5x_large_parity present, verdict unchanged
            plan84, sha84 = d112p5l._load_archived_plan(out_mv84, 'mv84')
            _write_shared_fold_models_and_predictions(out_mv84, plan84, sha84, accuracy=0.90, seed=8999)
            res_with_84 = d112p5b.compare(
                pooled_dir=out_mv88,
                mv75_dir=out_mv75,
                mv76_dir=out_mv76,
                mv74_dir=out_mv74,
                mv69_dir=out_mv69,
                mv82_dir=mv82_dir,
                mv84_dir=out_mv84,
                bootstrap_draws=40,
            )
            self.assertIn('mv84_5x_large_parity', res_with_84['comparisons'])
            p84 = res_with_84['comparisons']['mv84_5x_large_parity']
            self.assertEqual(p84['slice'], 'pooled_5x')
            self.assertEqual(len(p84['metrics']), 10)
            self.assertTrue(p84['folds_identical'])
            self.assertEqual(res_with_84['verdict'], res['verdict'])

            # 4. Negative: shared_train_floor failure must refuse
            fold0_meta = next((out_mv88 / 'fold-0').glob('*.json'))
            m_obj = json.loads(fold0_meta.read_text(encoding='utf-8'))
            m_obj['agreement']['role'] = 0.55
            fold0_meta.write_text(json.dumps(m_obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112p5b.verify_shared_train_floor(
                    out_mv88, plan88, sha88, json.loads((out_mv88 / 'predictions.json').read_text(encoding='utf-8'))
                )

    def test_evaluate_verdicts_exhaustive_both_verdicts_and_boundaries(self):
        # --- scaling_verdict branches ---
        # 1a. base_scales_beyond_3x via mv75_3x_vs_mv75_role_ci_lo > 0.0
        v1 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(role_ci_vs_mv75=(0.001, 0.030)))
        self.assertEqual(v1['scaling_verdict'], 'base_scales_beyond_3x')
        self.assertTrue(v1['non_regression_safe'])

        # 1b. base_scales_beyond_3x via >= 3 of 9 marks having mv75_3x_vs_mv75_050_ci_lo > 0.0
        v2 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            mark_overrides_vs_mv75={
                'hedged': (0.82, (0.002, 0.040)),
                'quantified': (0.89, (0.001, 0.025)),
                'boosted': (0.45, (0.010, 0.250)),
            }
        ))
        self.assertEqual(v2['scaling_verdict'], 'base_scales_beyond_3x')

        # 1c. base_scales_beyond_3x via mv78_vs_mv82_mv75_role_ci_lo > 0.0 AND mv75_3x_vs_mv75_role_delta >= 0.0
        v3 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv75=0.0,
            mv78_role_ci_vs_mv82_mv75=(0.005, 0.045),
        ))
        self.assertEqual(v3['scaling_verdict'], 'base_scales_beyond_3x')

        # 1d. mv78_vs_mv82_mv75_role_ci_lo > 0.0 but mv75_3x_vs_mv75_role_delta < 0.0 -> NOT base_scales_beyond_3x
        v3b = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv75=-0.001,
            mv78_role_ci_vs_mv82_mv75=(0.005, 0.045),
        ))
        self.assertEqual(v3b['scaling_verdict'], 'base_no_gain_over_3x_or_regressed')

        # 2a. base_matches_3x_with_rare_or_calibrated_gain via boosted PR-AUC
        v4a = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            rare_pr_auc_ci_vs_mv75={'boosted': (0.05, 0.25)},
        ))
        self.assertEqual(v4a['scaling_verdict'], 'base_matches_3x_with_rare_or_calibrated_gain')

        # 2b. base_matches_3x_with_rare_or_calibrated_gain via scope_or_limitation PR-AUC
        v4b = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            rare_pr_auc_ci_vs_mv75={'scope_or_limitation': (0.01, 0.12)},
        ))
        self.assertEqual(v4b['scaling_verdict'], 'base_matches_3x_with_rare_or_calibrated_gain')

        # 2c. base_matches_3x_with_rare_or_calibrated_gain via >= 1 passing mark oof_vs_050_ci_lo > 0.0
        v4c = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            full_5x_oof_vs_050_ci={'hedged': (0.002, 0.020)},
        ))
        self.assertEqual(v4c['scaling_verdict'], 'base_matches_3x_with_rare_or_calibrated_gain')

        # 3a. base_no_gain_over_3x_or_regressed when neutral
        v5 = d112p5b.evaluate_verdicts(**_make_verdict_inputs())
        self.assertEqual(v5['scaling_verdict'], 'base_no_gain_over_3x_or_regressed')

        # 3b. Regression: role delta_ci_hi < -0.02 -> non_regression_safe = False
        v6 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_ci_vs_mv75=(-0.050, -0.021),
            rare_pr_auc_ci_vs_mv75={'boosted': (0.10, 0.30)},
        ))
        self.assertFalse(v6['non_regression_safe'])
        self.assertEqual(v6['scaling_verdict'], 'base_no_gain_over_3x_or_regressed')

        # 3c. Regression: passing mark drops below 0.60 -> non_regression_safe = False
        v7 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_ci_vs_mv75=(0.01, 0.04),
            mark_overrides_vs_mv75={'hedged': (0.599, (-0.01, 0.01))},
        ))
        self.assertFalse(v7['non_regression_safe'])
        self.assertEqual(v7['scaling_verdict'], 'base_no_gain_over_3x_or_regressed')

        # 3d. Regression: passing mark delta_ci_hi < -0.02 -> non_regression_safe = False
        v8 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_ci_vs_mv75=(0.01, 0.04),
            mark_overrides_vs_mv75={'evaluative': (0.70, (-0.05, -0.021))},
        ))
        self.assertFalse(v8['non_regression_safe'])
        self.assertEqual(v8['scaling_verdict'], 'base_no_gain_over_3x_or_regressed')

        # 3e. shared_train_floor.ok = False -> both verdicts fail-closed
        v9 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            train_floor_ok=False,
            role_ci_vs_mv75=(0.02, 0.06),
            role_delta_vs_mv76=0.01,
            role_ci_vs_mv76=(-0.01, 0.03),
        ))
        self.assertEqual(v9['scaling_verdict'], 'base_no_gain_over_3x_or_regressed')
        self.assertEqual(v9['fast_vs_3x_large_verdict'], 'large_3x_still_beats_base_5x')

        # --- fast_vs_3x_large_verdict branches ---
        # 4a. base_5x_matches_or_beats_large_3x at exact boundary (-0.02)
        f1 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv76=-0.02,
            role_ci_vs_mv76=(-0.02, 0.01),
        ))
        self.assertEqual(f1['fast_vs_3x_large_verdict'], 'base_5x_matches_or_beats_large_3x')

        # 4b. Passing mark vs mv76 ci_hi < -0.02 disqualifies matches_or_beats -> falls to narrows if role > 0 vs mv75 & < 0 vs mv76
        f2 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv75=0.02,
            role_delta_vs_mv76=-0.005,
            role_ci_vs_mv76=(-0.015, 0.005),
            mark_overrides_vs_mv76={'hedged': (0.72, (-0.05, -0.021))},
        ))
        self.assertEqual(f2['fast_vs_3x_large_verdict'], 'base_5x_narrows_but_trails_large_3x')

        # 4c. base_5x_narrows_but_trails_large_3x when role_ci_lo < -0.02, delta_vs_mv75 > 0, delta_vs_mv76 < 0
        f3 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv75=0.015,
            role_delta_vs_mv76=-0.025,
            role_ci_vs_mv76=(-0.050, 0.000),
        ))
        self.assertEqual(f3['fast_vs_3x_large_verdict'], 'base_5x_narrows_but_trails_large_3x')

        # 4d. large_3x_still_beats_base_5x when delta_vs_mv75 <= 0 and trails large 3x
        f4 = d112p5b.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv75=0.0,
            role_delta_vs_mv76=-0.030,
            role_ci_vs_mv76=(-0.060, -0.005),
        ))
        self.assertEqual(f4['fast_vs_3x_large_verdict'], 'large_3x_still_beats_base_5x')

    def test_cli_freeze_and_compare_argument_forwarding(self):
        with mock.patch.object(d112p5b, 'freeze', return_value={'ok': True, 'stage': 'freeze'}) as m_frz:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = d112p5b.main(['freeze', '--out', '/tmp/mv88-cli'])
            self.assertEqual(rc, 0)
            self.assertEqual(m_frz.call_args.kwargs['out'], Path('/tmp/mv88-cli'))

        with mock.patch.object(d112p5b, 'compare', return_value={'ok': True, 'stage': 'compare'}) as m_cmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = d112p5b.main([
                    'compare',
                    '--out', '/tmp/mv88-cli',
                    '--mv84-dir', '/tmp/mv84-opt',
                    '--bootstrap-draws', '100',
                    '--write', '/tmp/mv88-cmp.json',
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(m_cmp.call_args.kwargs['pooled_dir'], Path('/tmp/mv88-cli'))
            self.assertEqual(m_cmp.call_args.kwargs['mv84_dir'], Path('/tmp/mv84-opt'))
            self.assertEqual(m_cmp.call_args.kwargs['bootstrap_draws'], 100)
            self.assertEqual(m_cmp.call_args.kwargs['out_path'], Path('/tmp/mv88-cmp.json'))


if __name__ == '__main__':
    unittest.main()
