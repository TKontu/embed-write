"""Tests-first unit suite for MV-84 Step 1 (experiments/d112_pooled_5x_large_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic 4-batch fixtures (MV-64 + MV-67 + MV-73 + MV-78 + MV-82 + MV-33 + ModernBERT-large)
carrying distinct private sentinel strings and non-eval context sentences (n_sents > eval_sentences)
to verify:
- ModernBERT-large path/revision/SHA-256 pinning, evidence-settled 5x recipe:
  mark_pos_weights={'boosted': 10.0} ONLY (scope_or_limitation NOT in mark_pos_weights),
  loss_weights={'role': 1.0, each of 9 marks: 1/9} (1:1, sum 2.0), arms=['shared'], lr=5e-5,
  epochs=24, warmup_share=0.1, sections_per_update=1, include_heading_and_para_marks=False,
  max_replacements=3, fresh disjoint seeds 84001..84006 & bootstrap seeds 84100..84400;
- Synthetic 4-batch pooling (mv64 + mv67 + mv73 + mv78): exact zero pairwise sentence-key overlap
  across all 6 pairs, mv64 refute_or_reject role masking with 9 marks preserved, slice_map.json
  provenance (mv64/mv67/mv73/mv78 + mv75_3x group), verbatim 24/24 + 9/9 fold preservation,
  strictly 7 private freeze files + preregistration JSON with 0 fits, 0 requests, $0.00 USD,
  zero private token leaks, and negative overlap / fold-leakage / tamper refusals;
- Local fail-closed _load_archived_plan: accepts archived mv76/mv81/mv75 plan with older
  code_sha256, refuses corrupted or missing required keys with SystemExit;
- End-to-end synthetic compare() covering all 6 comparison blocks
  (mv75_3x_subset_vs_mv76, mv75_3x_subset_vs_mv81, mv75_3x_subset_vs_mv75,
  mv67_subset_scaling_curve [vs mv69/mv74/mv75/mv76], mv78_subset_vs_mv82_mv76,
  pooled_5x_full_calibration), shared_train_floor >= 0.60 pass & < 0.60 refusal,
  and fixed full-sample operating points (zero per-draw max() convex bias);
- Exhaustive evaluate_verdicts coverage across scales_beyond_3x,
  matches_3x_with_rare_or_calibrated_gain, and no_gain_over_3x_or_regressed
  including boundary, train_floor, and regression conditions;
- CLI freeze and compare argument forwarding.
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
from experiments import d112_pooled_5x_large_rehearsal as d112p5l
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112w3
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from tests.test_d112_pooled_3x_large_role2x_rehearsal import (
    _add_non_eval_context_sentences,
    _write_shared_fold_models_and_predictions,
)
from tests.test_d112_pooled_3x_rehearsal import _make_synthetic_3x_fixture


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_5x_fixture(root: Path) -> dict:
    """Extend the synthetic 3x fixture (mv64 + mv67 + mv73) with disjoint synthetic MV-78 & MV-82."""
    fx = _make_synthetic_3x_fixture(root)
    _add_non_eval_context_sentences(fx)

    # Read mv64/mv67 docs and compute the exact 24-doc (here synthetic) fold map
    mv67_sizes: dict[str, int] = {}
    with (fx['mv67_dir'] / 'run' / 'table.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if raw.strip():
                r = json.loads(raw)
                mv67_sizes[r['doc']] = mv67_sizes.get(r['doc'], 0) + 1
    mv64_extra: dict[str, str] = {}
    doc_area: dict[str, str] = {}
    with (fx['mv64_dir'] / 'run' / 'table.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if raw.strip():
                r = json.loads(raw)
                doc_area[r['doc']] = r['area']
                if r['doc'] not in mv67_sizes:
                    mv64_extra[r['doc']] = r['area']

    fold_of_doc, _ = d112p._assign_pooled_folds(
        mv67_sizes,
        mv64_extra,
        n_folds=5,
        mv67_folds_seed=67004,
        extra_folds_seed=d112p5l.EXTRA_FOLDS_SEED,
    )

    # Pick one doc per fold (5 docs, subset of mv64 docs) for synthetic MV-78 with brand-new disjoint sections
    docs_by_fold: dict[int, list[str]] = {f: [] for f in range(5)}
    for d, f in sorted(fold_of_doc.items()):
        docs_by_fold[f].append(d)
    mv78_docs = [docs_by_fold[f][0] for f in range(5) if docs_by_fold[f]]

    mv78_dir = root / 'mv78-synth'
    (mv78_dir / 'run').mkdir(parents=True, exist_ok=True)

    roles = list(d112p5l.D112_V3_ROLES)
    marks = list(d112p5l.D112_V3_MARKS)

    mv78_sections: list[dict] = []
    mv78_rows: list[dict] = []
    mv78_folds_decl: dict[str, dict[str, int]] = {
        str(f): {'documents': 0, 'stretches': 0, 'sentences': 0} for f in range(5)
    }

    row_idx = 0
    for d_idx, doc in enumerate(mv78_docs):
        f = fold_of_doc[doc]
        area = doc_area[doc]
        mv78_folds_decl[str(f)]['documents'] += 1
        for s_num in range(2):
            sec_id = f'{doc}::mv78_sec_{s_num}'
            # 4 sentences per section; evaluate sentences 0, 1, 2 (sentence 3 is non-eval context)
            sents = [
                f'MV78_SECRET_{d_idx}_{s_num}_S{k} synthetic sentence text for pooling check.'
                for k in range(4)
            ]
            mv78_sections.append({
                'doc': doc,
                'section': sec_id,
                'area': area,
                'heading': f'MV78_HEADING_SECRET_{d_idx}_{s_num}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            })
            mv78_folds_decl[str(f)]['stretches'] += 1
            for k in range(3):
                r_label = roles[row_idx % len(roles)]
                m_obj = {}
                for m_idx, m in enumerate(marks):
                    if m == 'boosted':
                        ans = 'yes' if (row_idx % 5 == 0) else 'no'
                    elif m == 'scope_or_limitation':
                        ans = 'yes' if (row_idx % 4 == 1) else 'no'
                    else:
                        ans = 'yes' if ((row_idx + m_idx) % 2 == 0) else 'no'
                    m_obj[m] = {'A': ans, 'B': ans, 'soft': {'yes': 1.0, 'no': 0.0} if ans == 'yes' else {'yes': 0.0, 'no': 1.0}}
                mv78_rows.append({
                    'doc': doc,
                    'section': sec_id,
                    'sentence': k,
                    'area': area,
                    'role': {'A': r_label, 'B': r_label, 'soft': {r_label: 1.0}},
                    'marks': m_obj,
                })
                mv78_folds_decl[str(f)]['sentences'] += 1
                row_idx += 1

    sec_path = mv78_dir / 'sections.jsonl'
    sec_path.write_text(''.join(json.dumps(s) + '\n' for s in mv78_sections), encoding='utf-8')
    tbl_path = mv78_dir / 'run' / 'table.jsonl'
    tbl_path.write_text(''.join(json.dumps(r) + '\n' for r in mv78_rows), encoding='utf-8')

    rep78 = {
        'row': 'MV-78',
        'table_sha256': _sha256_file(tbl_path),
        'roles': [{'name': r, 'kappa': 0.78} for r in roles],
        'marks': [{'name': m, 'kappa': 0.80} for m in marks],
        'overall_role_kappa': {'kappa': 0.78, 'kappa_ci_95': [0.70, 0.85]},
        'mean_mark_kappa': 0.80,
    }
    rep_path = mv78_dir / 'run' / 'report.json'
    rep_path.write_text(json.dumps(rep78, indent=2), encoding='utf-8')

    frz78 = {
        'row': 'MV-78',
        'sha256': {'sections.jsonl': _sha256_file(sec_path)},
        'slice': {
            'exclusions': {
                'mv33_docs_overlap': 0,
                'test_half_docs_overlap': 0,
                'sentence_keys_overlap': 0,
            },
        },
        'mv75_folds': mv78_folds_decl,
    }
    frz_path = mv78_dir / 'freeze.json'
    frz_path.write_text(json.dumps(frz78, indent=2), encoding='utf-8')

    mv78_hashes = {
        'sections.jsonl': _sha256_file(sec_path),
        'freeze.json': _sha256_file(frz_path),
        'run/table.jsonl': _sha256_file(tbl_path),
        'run/report.json': _sha256_file(rep_path),
    }

    # Build matching synthetic MV-82 compat dir (sections_compat.jsonl, table_compat.jsonl, freeze.json)
    mv82_dir = root / 'mv82-synth'
    mv82_dir.mkdir(parents=True, exist_ok=True)
    mv82_secs_compat = d112ext._deduplicate_mv78_sections(mv78_sections)
    mv82_tbl_compat = d112ext._build_table_compat(
        mv78_rows, mv82_secs_compat, fold_of_doc, [*roles, 'other'], marks, True
    )
    mv82_sec_path = mv82_dir / 'sections_compat.jsonl'
    mv82_tbl_path = mv82_dir / 'table_compat.jsonl'
    mv82_sec_path.write_text(''.join(json.dumps(s) + '\n' for s in mv82_secs_compat), encoding='utf-8')
    mv82_tbl_path.write_text(''.join(json.dumps(r) + '\n' for r in mv82_tbl_compat), encoding='utf-8')
    mv82_frz_path = mv82_dir / 'freeze.json'
    mv82_frz_path.write_text(json.dumps({'row': 'MV-82', 'complete': True}, indent=2), encoding='utf-8')
    mv82_compat_hashes = {
        'sections_compat.jsonl': _sha256_file(mv82_sec_path),
        'table_compat.jsonl': _sha256_file(mv82_tbl_path),
    }

    fx['mv78_dir'] = mv78_dir
    fx['mv78_hashes'] = mv78_hashes
    fx['mv78_rows'] = mv78_rows
    fx['mv82_dir'] = mv82_dir
    fx['mv82_compat_hashes'] = mv82_compat_hashes
    fx['fold_of_doc'] = fold_of_doc
    return fx


def _make_verdict_inputs(
    *,
    train_floor_ok: bool = True,
    role_delta_vs_mv76: float = 0.015,
    role_ci_vs_mv76: tuple[float, float] = (-0.005, 0.035),
    mark_overrides_vs_mv76: dict[str, tuple[float, tuple[float, float]]] | None = None,
    rare_pr_auc_ci_vs_mv76: dict[str, tuple[float, float]] | None = None,
    mv78_role_ci_vs_mv82: tuple[float, float] = (-0.010, 0.030),
    full_5x_oof_vs_050_ci: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """Build synthetic compare blocks for exhaustive evaluate_verdicts testing."""
    metrics_76: dict[str, dict] = {
        'shared__role': {
            'pooled': {'figure': 0.70 + role_delta_vs_mv76, 'interval': [0.66, 0.75]},
            'baseline': {'figure': 0.70, 'interval': [0.66, 0.74]},
            'delta': {'figure': role_delta_vs_mv76, 'interval': [role_ci_vs_mv76[0], role_ci_vs_mv76[1]]},
        },
    }
    ov = mark_overrides_vs_mv76 or {}
    for m in d112p5l.D112_V3_MARKS:
        if m in ov:
            m_k, m_ci = ov[m]
        elif m in d112p5l.PASSING_MARKS:
            m_k, m_ci = 0.75, (-0.010, 0.015)
        else:
            m_k, m_ci = 0.35, (-0.020, 0.040)
        metrics_76[f'shared__{m}'] = {
            'pooled': {'figure': m_k, 'interval': [m_k - 0.03, m_k + 0.03]},
            'baseline': {'figure': m_k, 'interval': [m_k - 0.03, m_k + 0.03]},
            'delta': {'figure': 0.5 * (m_ci[0] + m_ci[1]), 'interval': [m_ci[0], m_ci[1]]},
        }

    rare_ov = rare_pr_auc_ci_vs_mv76 or {}
    rare_marks_76: dict[str, dict] = {}
    for m in d112p5l.RARE_MARKS:
        pr_ci = rare_ov.get(m, (-0.020, 0.050))
        rare_marks_76[m] = {
            'delta_pr_auc': {'figure': 0.5 * (pr_ci[0] + pr_ci[1]), 'interval': [pr_ci[0], pr_ci[1]]},
        }

    mv78_block = {
        'metrics': {
            'shared__role': {
                'pooled': {'figure': 0.73, 'interval': [0.69, 0.77]},
                'baseline': {'figure': 0.72, 'interval': [0.68, 0.76]},
                'delta': {
                    'figure': 0.5 * (mv78_role_ci_vs_mv82[0] + mv78_role_ci_vs_mv82[1]),
                    'interval': [mv78_role_ci_vs_mv82[0], mv78_role_ci_vs_mv82[1]],
                },
            },
        },
    }

    cal_ov = full_5x_oof_vs_050_ci or {}
    cal_marks: dict[str, dict] = {}
    for m in d112p5l.D112_V3_MARKS:
        c_ci = cal_ov.get(m, (-0.015, 0.015))
        cal_marks[m] = {
            'delta_oof_vs_050': {'figure': 0.5 * (c_ci[0] + c_ci[1]), 'interval': [c_ci[0], c_ci[1]]},
        }

    return {
        'shared_train_floor': {'ok': train_floor_ok, 'bar': 0.60, 'failures': []},
        'mv75_3x_subset_vs_mv76': {
            'shared_heads': {'metrics': metrics_76},
            'rare_marks_calibrated': {'marks': rare_marks_76},
        },
        'mv78_subset_vs_mv82_mv76': mv78_block,
        'pooled_5x_full_calibration': {'marks': cal_marks},
    }


class D112Pooled5xLargeRehearsalTests(unittest.TestCase):
    def test_build_config_settled_5x_recipe_and_fresh_disjoint_seeds(self):
        self.assertEqual(d112p5l.ROW, 'MV-84')
        self.assertEqual(d112p5l.GATE, 'd112_pooled_5x_large_rehearsal')
        self.assertEqual(d112p5l.OUT, Path('/work/embed-write/output/moves/mv84-r313'))
        self.assertEqual(d112p5l.MODERNBERT_LARGE_DIR, d112p3l.MODERNBERT_LARGE_DIR)
        self.assertEqual(d112p5l.MODERNBERT_LARGE_SHA256, d112p3l.MODERNBERT_LARGE_SHA256)
        self.assertEqual(d112p5l.MV84_MARK_POS_WEIGHTS, {'boosted': 10.0})
        self.assertNotIn('scope_or_limitation', d112p5l.MV84_MARK_POS_WEIGHTS)
        self.assertEqual(d112p5l.ARMS, ['shared'])
        self.assertEqual(d112p5l.SELECTED_LR, 5e-5)
        self.assertEqual(d112p5l.EPOCHS, 24)
        self.assertFalse(d112p5l.INCLUDE_HEADING_AND_PARA_MARKS)
        self.assertEqual(d112p5l.BASE_SEEDS, [84001, 84002, 84003])
        self.assertEqual(d112p5l.REPLACEMENT_SEEDS, [84004, 84005, 84006])
        self.assertEqual(
            d112p5l.STALL_RULE,
            {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
        )
        self.assertEqual(
            d112p5l.SUBSET_BOOTSTRAP_SEEDS,
            {
                'mv75_3x': 84100,
                'pooled_5x': 84100,
                'mv67_subset': 84200,
                'mv78_subset': 84300,
                'pooled_5x_calibration': 84400,
            },
        )

        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_5x_fixture(Path(td))
            cfg = d112p5l.build_config(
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
            self.assertEqual(validated['training']['learning_rate'], 5e-5)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            self.assertEqual(validated['training']['sections_per_update'], 1)
            self.assertEqual(validated['training']['seeds'], [84001, 84002, 84003])
            self.assertEqual(validated['training']['replacement_seeds'], [84004, 84005, 84006])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 84100)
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
                | {
                    d112ext.MV75_BOOTSTRAP_SEED,
                    d112ext.MV76_BOOTSTRAP_SEED,
                    d112ext.SCALING_BOOTSTRAP_SEED,
                    d112ext.THRESHOLD_BOOTSTRAP_SEED,
                }
            )
            mv84_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | set(d112p5l.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            self.assertTrue(prior_seeds.isdisjoint(mv84_seeds))

    def test_synthetic_4batch_pooling_freeze_invariants_and_negative_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_5x_fixture(root)
            out_dir = root / 'mv84'
            rec_path = root / 'prereg_mv84.json'

            summary = d112p5l.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                out=out_dir,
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
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg={'kind': 'dummy', 'dim': 16},
            )

            # Strictly 7 private Step 1 files
            expected_files = {
                'sections_compat.jsonl',
                'report_compat.json',
                'table_compat.jsonl',
                'slice_map.json',
                'config.json',
                'plan.json',
                'freeze.json',
            }
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)
            self.assertTrue(rec_path.is_file())
            self.assertEqual(summary['fits_run'], 0)
            self.assertEqual(summary['requests_sent'], 0)
            self.assertEqual(summary['cloud_spend_usd'], 0.0)
            self.assertEqual(summary['mark_pos_weights'], {'boosted': 10.0})

            # Verify 6-pair zero overlap & slice_map provenance
            self.assertEqual(summary['pooling']['sentence_key_overlap'], 0)
            self.assertEqual(
                summary['pooling']['sentence_key_overlap_by_pair'],
                {'64_67': 0, '64_73': 0, '64_78': 0, '67_73': 0, '67_78': 0, '73_78': 0},
            )
            self.assertEqual(summary['pooling']['mv33_docs_overlap'], 0)
            self.assertEqual(summary['pooling']['document_fold_leakage'], 0)
            self.assertGreater(summary['pooling']['masked_refute_or_reject_rows'], 0)

            smap = json.loads((out_dir / 'slice_map.json').read_text(encoding='utf-8'))
            self.assertEqual(set(smap['entries'].values()), {'mv64', 'mv67', 'mv73', 'mv78'})
            self.assertEqual(
                smap['counts']['mv75_3x'],
                smap['counts']['mv64'] + smap['counts']['mv67'] + smap['counts']['mv73'],
            )
            self.assertEqual(
                smap['counts']['total'],
                smap['counts']['mv75_3x'] + smap['counts']['mv78'],
            )
            self.assertEqual(smap['groups']['mv75_3x'], ['mv64', 'mv67', 'mv73'])

            # Verify mv64 refute_or_reject masked for role while 9 marks preserved & verbatim fold parity
            tbl_rows = [
                json.loads(line)
                for line in (out_dir / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertEqual(len(tbl_rows), smap['counts']['total'])
            for r in tbl_rows:
                self.assertEqual(r['fold'], fx['fold_of_doc'][r['doc']])
                self.assertNotEqual(r['role']['A'], 'refute_or_reject')
                self.assertNotEqual(r['role']['B'], 'refute_or_reject')
                self.assertEqual(set(r['marks'].keys()), set(d112p5l.D112_V3_MARKS))

            # Verify zero private sentinel leak in preregistration record
            rec_text = rec_path.read_text(encoding='utf-8')
            self.assertNotIn('MV78_SECRET_', rec_text)
            self.assertNotIn('MV78_HEADING_SECRET_', rec_text)

            # Negative 1: refuse re-freeze into existing dir
            with self.assertRaises(SystemExit):
                d112p5l.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    out=out_dir,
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
                    encoder_cfg={'kind': 'dummy', 'dim': 16},
                )

            # Negative 2: refuse mv78 tamper (hash mismatch)
            bad_hashes = dict(fx['mv78_hashes'])
            bad_hashes['run/table.jsonl'] = '0' * 64
            with self.assertRaises(SystemExit):
                d112p5l.verify_inputs(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=fx['mv73_hashes'],
                    expected_mv78_sha256=bad_hashes,
                    expected_mv82_compat_sha256=fx['mv82_compat_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                )

            # Negative 3: refuse sentence-key overlap between mv78 and mv67
            mv78_ov = root / 'mv78-overlap'
            (mv78_ov / 'run').mkdir(parents=True, exist_ok=True)
            for rel in ('sections.jsonl', 'freeze.json', 'run/report.json'):
                (mv78_ov / rel).write_bytes((fx['mv78_dir'] / rel).read_bytes())
            first_mv67_row = json.loads(
                (fx['mv67_dir'] / 'run' / 'table.jsonl').read_text(encoding='utf-8').splitlines()[0]
            )
            ov_rows = [first_mv67_row, *fx['mv78_rows'][1:]]
            (mv78_ov / 'run' / 'table.jsonl').write_text(
                ''.join(json.dumps(r) + '\n' for r in ov_rows), encoding='utf-8'
            )
            ov_hashes = {
                rel: _sha256_file(mv78_ov / rel)
                for rel in ('sections.jsonl', 'freeze.json', 'run/table.jsonl', 'run/report.json')
            }
            with self.assertRaises(SystemExit):
                d112p5l.verify_inputs(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    mv78_dir=mv78_ov,
                    mv82_dir=None,
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=fx['mv73_hashes'],
                    expected_mv78_sha256=ov_hashes,
                    expected_mv82_compat_sha256=None,
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                )

            # Negative 4: refuse mv78 fold mismatch in freeze.json
            mv78_bad_fold = root / 'mv78-bad-fold'
            (mv78_bad_fold / 'run').mkdir(parents=True, exist_ok=True)
            for rel in ('sections.jsonl', 'run/table.jsonl', 'run/report.json'):
                (mv78_bad_fold / rel).write_bytes((fx['mv78_dir'] / rel).read_bytes())
            bad_frz = json.loads((fx['mv78_dir'] / 'freeze.json').read_text(encoding='utf-8'))
            bad_frz['mv75_folds']['0']['documents'] += 1
            (mv78_bad_fold / 'freeze.json').write_text(json.dumps(bad_frz), encoding='utf-8')
            bf_hashes = {
                rel: _sha256_file(mv78_bad_fold / rel)
                for rel in ('sections.jsonl', 'freeze.json', 'run/table.jsonl', 'run/report.json')
            }
            with self.assertRaises(SystemExit):
                d112p5l.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    mv78_dir=mv78_bad_fold,
                    mv82_dir=None,
                    out=root / 'mv84-bad-fold',
                    record_path=None,
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv69_table_compat_path=None,
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=fx['mv73_hashes'],
                    expected_mv78_sha256=bf_hashes,
                    expected_mv82_compat_sha256=None,
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg={'kind': 'dummy', 'dim': 16},
                )

    def test_load_archived_plan_accepts_older_code_sha_and_refuses_corrupt_or_missing_keys(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_5x_fixture(root)
            out_dir = root / 'mv76-archived'
            d112p3l.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                out=out_dir,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg={'kind': 'dummy', 'dim': 16},
            )

            # Mutate code_sha256 to simulate older archived MV-76/MV-75/MV-81 plan
            plan_path = out_dir / 'plan.json'
            plan_obj = json.loads(plan_path.read_text(encoding='utf-8'))
            plan_obj['code_sha256'] = {'move_tagger_multi.py': 'a' * 64}
            plan_path.write_text(json.dumps(plan_obj, indent=2), encoding='utf-8')

            rebuilt, plan_sha = d112p5l._load_archived_plan(out_dir, 'mv76')
            self.assertEqual(plan_sha, _sha256_file(plan_path))
            self.assertEqual(rebuilt.folds, 5)

            # Corrupt a non-code_sha256 field -> must refuse
            bad1 = dict(plan_obj)
            bad1['folds'] = 99
            plan_path.write_text(json.dumps(bad1), encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112p5l._load_archived_plan(out_dir, 'mv76')

            # Missing required key (files_sha256) -> must refuse
            bad2 = dict(plan_obj)
            del bad2['files_sha256']
            plan_path.write_text(json.dumps(bad2), encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112p5l._load_archived_plan(out_dir, 'mv76')

            # Malformed code_sha256 (not 64 hex) -> must refuse
            bad3 = dict(plan_obj)
            bad3['code_sha256'] = {'move_tagger_multi.py': 'not-a-sha'}
            plan_path.write_text(json.dumps(bad3), encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112p5l._load_archived_plan(out_dir, 'mv76')

    def test_compare_end_to_end_all_six_blocks_train_floor_and_fixed_operating_points(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_5x_fixture(root)

            out_mv84 = root / 'mv84'
            out_mv76 = root / 'mv76'
            out_mv81 = root / 'mv81'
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
                encoder_cfg={'kind': 'dummy', 'dim': 16},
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
                encoder_cfg={'kind': 'dummy', 'dim': 16},
            )
            d112p3l.freeze(out=out_mv76, record_path=None, **common_3x)
            d112rpw.freeze(out=out_mv81, record_path=None, expected_mv76_data_sha256=None, **common_3x)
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
                encoder_cfg={'kind': 'dummy', 'dim': 16},
            )
            d112v3.freeze(
                mv67_dir=fx['mv67_dir'],
                out=out_mv69,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg={'kind': 'dummy', 'dim': 16},
            )

            # Simulate older archived code_sha256 on mv69/mv74/mv75/mv76/mv81
            for d in (out_mv69, out_mv74, out_mv75, out_mv76, out_mv81):
                pp = d / 'plan.json'
                po = json.loads(pp.read_text(encoding='utf-8'))
                po['code_sha256'] = {'move_tagger_multi.py': 'b' * 64}
                pp.write_text(json.dumps(po, indent=2), encoding='utf-8')

            plan84, sha84 = mtm._planned(out_mv84)
            _write_shared_fold_models_and_predictions(out_mv84, plan84, sha84, accuracy=0.88, seed=8401)
            for idx, d in enumerate((out_mv69, out_mv74, out_mv75, out_mv76, out_mv81), start=1):
                pl, sh = d112p5l._load_archived_plan(d, d.name)
                _write_shared_fold_models_and_predictions(d, pl, sh, accuracy=0.72 + 0.02 * idx, seed=8500 + idx)

            # Write synthetic MV-82 score_meta.json and mv76_predictions.npz aligned with mv82/table_compat.jsonl
            mv82_dir = fx['mv82_dir']
            mv82_tbl = [
                json.loads(line)
                for line in (mv82_dir / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            rng = np.random.default_rng(8499)
            n82 = len(mv82_tbl)
            npz82: dict[str, np.ndarray] = {}
            for head in plan84.active_heads:
                classes = plan84.head_classes[head]
                arr = np.full((3, n82, len(classes)), 0.1 / max(1, len(classes) - 1), dtype=np.float64)
                for i, row in enumerate(mv82_tbl):
                    truth = row['agreed_role'] if head == 'role' else row['agreed_marks'][head]
                    c_idx = classes.index(truth) if (truth in classes and rng.random() < 0.78) else int(rng.integers(0, len(classes)))
                    arr[:, i, :] = 0.05 / max(1, len(classes) - 1)
                    arr[:, i, c_idx] = 0.95
                npz82[f'shared__{head}'] = arr
            npz82_path = mv82_dir / 'mv76_predictions.npz'
            np.savez(npz82_path, **npz82)
            score_meta = {
                'row': 'MV-82',
                'complete': True,
                'freeze_sha256': _sha256_file(mv82_dir / 'freeze.json'),
                'mv76_predictions_sha256': _sha256_file(npz82_path),
                'n_eval_sentences': n82,
            }
            (mv82_dir / 'score_meta.json').write_text(json.dumps(score_meta, indent=2), encoding='utf-8')

            out_cmp = root / 'compare.json'
            res = d112p5l.compare(
                pooled_dir=out_mv84,
                mv76_dir=out_mv76,
                mv81_dir=out_mv81,
                mv75_dir=out_mv75,
                mv74_dir=out_mv74,
                mv69_dir=out_mv69,
                mv82_dir=mv82_dir,
                bootstrap_draws=40,
                out_path=out_cmp,
            )

            self.assertTrue(out_cmp.is_file())
            self.assertTrue(res['shared_train_floor']['ok'])
            self.assertEqual(res['shared_train_floor']['checked_head_slots'], 150)

            cmps = res['comparisons']
            expected_blocks = {
                'mv75_3x_subset_vs_mv76',
                'mv75_3x_subset_vs_mv81',
                'mv75_3x_subset_vs_mv75',
                'mv67_subset_scaling_curve',
                'mv78_subset_vs_mv82_mv76',
                'pooled_5x_full_calibration',
            }
            self.assertEqual(set(cmps.keys()), expected_blocks)

            # Check mv75_3x_subset_vs_mv76 has shared_heads + rare_marks_calibrated with fixed best_mode
            b76 = cmps['mv75_3x_subset_vs_mv76']
            self.assertIn('shared__role', b76['shared_heads']['metrics'])
            self.assertEqual(set(b76['rare_marks_calibrated']['marks'].keys()), set(d112p5l.RARE_MARKS))
            for rm in d112p5l.RARE_MARKS:
                rm_blk = b76['rare_marks_calibrated']['marks'][rm]
                self.assertIn(rm_blk['mv84_best_mode'], ('0.50', 'oof'))
                self.assertIn(rm_blk['baseline_best_mode'], ('0.50', 'oof'))
                # Verify delta_best figure equals fixed-mode difference (no per-draw max() bias)
                p_fig = rm_blk['mv84_kappa_050']['figure'] if rm_blk['mv84_best_mode'] == '0.50' else rm_blk['mv84_kappa_oof']['figure']
                b_fig = rm_blk['baseline_kappa_050']['figure'] if rm_blk['baseline_best_mode'] == '0.50' else rm_blk['baseline_kappa_oof']['figure']
                self.assertAlmostEqual(rm_blk['delta_best']['figure'], p_fig - b_fig, places=12)

            # Check mv75_3x_subset_vs_mv81 has shared_heads + rare_marks_calibrated
            b81 = cmps['mv75_3x_subset_vs_mv81']
            self.assertIn('shared__role', b81['shared_heads']['metrics'])
            self.assertEqual(set(b81['rare_marks_calibrated']['marks'].keys()), set(d112p5l.RARE_MARKS))

            # Check mv67_subset_scaling_curve has all 4 baselines
            self.assertEqual(
                set(cmps['mv67_subset_scaling_curve'].keys()),
                {'vs_mv69', 'vs_mv74', 'vs_mv75', 'vs_mv76'},
            )

            # Check mv78_subset_vs_mv82_mv76 has all 10 heads
            self.assertEqual(len(cmps['mv78_subset_vs_mv82_mv76']['metrics']), 10)
            self.assertTrue(cmps['mv78_subset_vs_mv82_mv76']['folds_identical'])

            # Check pooled_5x_full_calibration has shared__role + all 9 marks with PR-AUC/ROC-AUC/Brier/ECE
            cal_blk = cmps['pooled_5x_full_calibration']
            self.assertIn('shared__role', cal_blk)
            self.assertEqual(set(cal_blk['marks'].keys()), set(d112p5l.D112_V3_MARKS))
            for m in d112p5l.D112_V3_MARKS:
                mb = cal_blk['marks'][m]
                self.assertEqual(len(mb['fold_thresholds']), 5)
                self.assertIn('delta_oof_vs_050', mb)
                for tf_key in ('pr_auc', 'roc_auc', 'brier', 'ece_10'):
                    self.assertIn(tf_key, mb['threshold_free'])

            # Check verdict is one of the 3 exhaustive outcomes
            self.assertIn(
                res['verdict']['verdict'],
                ('scales_beyond_3x', 'matches_3x_with_rare_or_calibrated_gain', 'no_gain_over_3x_or_regressed'),
            )

            # Negative: shared_train_floor failure must refuse
            fold0_meta = next((out_mv84 / 'fold-0').glob('*.json'))
            m_obj = json.loads(fold0_meta.read_text(encoding='utf-8'))
            m_obj['agreement']['role'] = 0.55
            fold0_meta.write_text(json.dumps(m_obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                d112p5l.verify_shared_train_floor(
                    out_mv84, plan84, sha84, json.loads((out_mv84 / 'predictions.json').read_text(encoding='utf-8'))
                )

    def test_evaluate_verdicts_exhaustive_branches_and_boundaries(self):
        # 1. scales_beyond_3x via mv75_3x_vs_mv76_role_ci_lo > 0.0
        v1 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(role_ci_vs_mv76=(0.001, 0.030)))
        self.assertEqual(v1['verdict'], 'scales_beyond_3x')
        self.assertTrue(v1['non_regression_safe'])

        # 2. scales_beyond_3x via >= 3 of 9 marks having mv75_3x_vs_mv76_050_ci_lo > 0.0
        v2 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            mark_overrides_vs_mv76={
                'hedged': (0.82, (0.002, 0.040)),
                'quantified': (0.89, (0.001, 0.025)),
                'boosted': (0.45, (0.010, 0.250)),
            }
        ))
        self.assertEqual(v2['verdict'], 'scales_beyond_3x')

        # 3. scales_beyond_3x via mv78_vs_mv82_role_ci_lo > 0.0 AND mv75_3x_vs_mv76_role_delta >= 0.0
        v3 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv76=0.0,
            mv78_role_ci_vs_mv82=(0.005, 0.045),
        ))
        self.assertEqual(v3['verdict'], 'scales_beyond_3x')

        # 3b. mv78_vs_mv82_role_ci_lo > 0.0 but mv75_3x_vs_mv76_role_delta < 0.0 -> NOT scales_beyond_3x
        v3b = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            role_delta_vs_mv76=-0.001,
            mv78_role_ci_vs_mv82=(0.005, 0.045),
        ))
        self.assertEqual(v3b['verdict'], 'no_gain_over_3x_or_regressed')

        # 4. matches_3x_with_rare_or_calibrated_gain via boosted_pr_auc_vs_mv76_ci_lo > 0.0
        v4a = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            rare_pr_auc_ci_vs_mv76={'boosted': (0.05, 0.25)},
        ))
        self.assertEqual(v4a['verdict'], 'matches_3x_with_rare_or_calibrated_gain')

        # 5. matches_3x_with_rare_or_calibrated_gain via scope_pr_auc_vs_mv76_ci_lo > 0.0
        v4b = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            rare_pr_auc_ci_vs_mv76={'scope_or_limitation': (0.01, 0.12)},
        ))
        self.assertEqual(v4b['verdict'], 'matches_3x_with_rare_or_calibrated_gain')

        # 6. matches_3x_with_rare_or_calibrated_gain via >= 1 passing mark oof_vs_050_ci_lo > 0.0 on full 5x
        v4c = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            full_5x_oof_vs_050_ci={'hedged': (0.002, 0.020)},
        ))
        self.assertEqual(v4c['verdict'], 'matches_3x_with_rare_or_calibrated_gain')

        # 7. no_gain_over_3x_or_regressed when neutral
        v5 = d112p5l.evaluate_verdicts(**_make_verdict_inputs())
        self.assertEqual(v5['verdict'], 'no_gain_over_3x_or_regressed')

        # 8. Regression: role delta_ci_hi < -0.02 -> non_regression_safe = False -> no_gain_over_3x_or_regressed
        v6 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            role_ci_vs_mv76=(-0.050, -0.021),
            rare_pr_auc_ci_vs_mv76={'boosted': (0.10, 0.30)},
        ))
        self.assertFalse(v6['non_regression_safe'])
        self.assertEqual(v6['verdict'], 'no_gain_over_3x_or_regressed')

        # 9. Regression: passing mark drops below 0.60 -> non_regression_safe = False
        v7 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            role_ci_vs_mv76=(0.01, 0.04),
            mark_overrides_vs_mv76={'hedged': (0.599, (-0.01, 0.01))},
        ))
        self.assertFalse(v7['non_regression_safe'])
        self.assertEqual(v7['verdict'], 'no_gain_over_3x_or_regressed')

        # 10. Regression: passing mark delta_ci_hi < -0.02 -> non_regression_safe = False
        v8 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            role_ci_vs_mv76=(0.01, 0.04),
            mark_overrides_vs_mv76={'evaluative': (0.70, (-0.05, -0.021))},
        ))
        self.assertFalse(v8['non_regression_safe'])
        self.assertEqual(v8['verdict'], 'no_gain_over_3x_or_regressed')

        # 11. shared_train_floor.ok = False -> no_gain_over_3x_or_regressed even with positive role CI
        v9 = d112p5l.evaluate_verdicts(**_make_verdict_inputs(
            train_floor_ok=False,
            role_ci_vs_mv76=(0.02, 0.06),
        ))
        self.assertEqual(v9['verdict'], 'no_gain_over_3x_or_regressed')

    def test_cli_freeze_and_compare_argument_forwarding(self):
        with mock.patch.object(d112p5l, 'freeze', return_value={'ok': True, 'stage': 'freeze'}) as m_frz:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = d112p5l.main(['freeze', '--out', '/tmp/mv84-cli'])
            self.assertEqual(rc, 0)
            self.assertEqual(m_frz.call_args.kwargs['out'], Path('/tmp/mv84-cli'))

        with mock.patch.object(d112p5l, 'compare', return_value={'ok': True, 'stage': 'compare'}) as m_cmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = d112p5l.main([
                    'compare',
                    '--out', '/tmp/mv84-cli',
                    '--bootstrap-draws', '100',
                    '--write', '/tmp/mv84-cmp.json',
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(m_cmp.call_args.kwargs['pooled_dir'], Path('/tmp/mv84-cli'))
            self.assertEqual(m_cmp.call_args.kwargs['bootstrap_draws'], 100)
            self.assertEqual(m_cmp.call_args.kwargs['out_path'], Path('/tmp/mv84-cmp.json'))


if __name__ == '__main__':
    unittest.main()
