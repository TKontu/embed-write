"""Tests-first unit suite for MV-80 Step 1 (experiments/d112_pooled_3x_large_role2x_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-64 + MV-67 + MV-73 + MV-33 + ModernBERT-large fixtures carrying distinct
private sentinel strings and non-eval context sentences (n_sents > eval_sentences) to verify:
- ModernBERT-large path/revision/SHA-256 pinning, role=2.0 / each of 9 marks=1/9 (sum 3.0),
  arms=['shared'], lr=5e-5, include_heading_and_para_marks=False, max_replacements=3,
  fresh seeds 80001..80006 disjoint from all prior rehearsals (including MV-76 and MV-77),
- deterministic byte-identical freeze() producing strictly the 7 Step 1 private files +
  preregistration JSON with 0 fits, 0 requests, $0.00 USD, verbatim data/fold parity with MV-76,
  and zero private token leaks,
- synthetic end-to-end freeze -> move_tagger_multi.plan -> compare covering all 6 paired
  comparisons (pooled_3x_vs_mv76_shared, pooled_3x_role_vs_mv76_only_role,
  pooled_3x_vs_mv75_shared, mv67/mv64/mv73_subset_vs_mv76) with non-eval context sentences
  (n_sents > eval_sentences) and independent paired-bootstrap math verification,
- exhaustive evaluate_verdict coverage across adopt_role2x_for_5x (both sub-branches),
  neutral_keep_mv76_1to1, and reject_role2x_keep_mv76_1to1 (both mark-regression and role-drop),
- shared-arm train_floor verification passing >= 0.60 and refusing < 0.60 / None agreement,
- negative overlap, exclusion-key, tamper, and incomplete predictions.json refusals,
- CLI freeze and compare argument forwarding.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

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
from tests.test_d112_pooled_3x_rehearsal import (
    _make_synthetic_3x_fixture,
    _sha256_file,
    _write_predictions_pair,
)


def _independent_paired_bootstrap(
    eval_docs: list[str],
    p_preds: list[str],
    b_preds: list[str],
    eval_truth: list[str],
    draws: int,
    seed: int,
) -> dict[str, dict]:
    """Independent recomputation of paired document-level bootstrap kappa & delta."""
    def _fn(weights):
        kp = mi.kappa(p_preds, eval_truth, weights)
        kb = mi.kappa(b_preds, eval_truth, weights)
        return {'pooled': kp, 'baseline': kb, 'delta': kp - kb}

    return mtm._bootstrap_ci(eval_docs, draws, seed, _fn)


def _add_non_eval_context_sentences(fx: dict) -> None:
    """Append extra non-eval context sentences to synthetic sections.jsonl files so n_sents > eval_sentences."""
    for dir_key, hash_key in (
        ('mv64_dir', 'mv64_hashes'),
        ('mv67_dir', 'mv67_hashes'),
        ('mv73_dir', 'mv73_hashes'),
    ):
        sec_path = fx[dir_key] / 'sections.jsonl'
        updated_lines = []
        for raw in sec_path.read_text(encoding='utf-8').splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            paras = obj.get('paragraphs', [])
            if paras:
                frame = paras[-1].get('frame', [])
                frame.append(
                    f'Context-only background sentence with {fx["secret_corpus_token"]}.'
                )
            updated_lines.append(json.dumps(obj, ensure_ascii=False))
        sec_path.write_text('\n'.join(updated_lines) + '\n', encoding='utf-8')
        new_sec_sha = _sha256_file(sec_path)
        fx[hash_key]['sections.jsonl'] = new_sec_sha
        frz_path = fx[dir_key] / 'freeze.json'
        frz = json.loads(frz_path.read_text(encoding='utf-8'))
        frz['sha256']['sections.jsonl'] = new_sec_sha
        frz_path.write_text(json.dumps(frz, indent=2) + '\n', encoding='utf-8')
        fx[hash_key]['freeze.json'] = _sha256_file(frz_path)


def _write_shared_fold_models_and_predictions(
    run_dir: Path,
    plan_obj: mtm.Plan,
    plan_sha: str,
    *,
    accuracy: float,
    seed: int,
    train_agreement: float = 0.85,
    override_agreement: tuple[int, int, str, float | None] | None = None,
) -> None:
    """Write predictions.npz, fold-{f}/shared-s{s}.json metadata, and predictions.json with selected_models."""
    _write_predictions_pair(run_dir, plan_obj, plan_sha, accuracy=accuracy, seed=seed)
    seeds = list(plan_obj.config['training']['seeds'])
    selected_models: dict[str, dict[str, list[dict]]] = {
        f'shared__{h}': {} for h in plan_obj.active_heads
    }
    for f in range(plan_obj.folds):
        fold_dir = run_dir / f'fold-{f}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        for s in seeds:
            stem = f'shared-s{s}'
            agreements = {h: train_agreement for h in plan_obj.active_heads}
            if override_agreement is not None:
                ov_f, ov_s, ov_h, ov_val = override_agreement
                if f == ov_f and s == ov_s:
                    agreements[ov_h] = ov_val
            w_sha = f'{f:02x}{s:08x}' + 'a' * 54
            meta = {
                'plan_sha256': plan_sha,
                'arm': 'shared',
                'fold': f,
                'seed': s,
                'active_heads': list(plan_obj.active_heads),
                'learning_rate': plan_obj.config['training']['learning_rate'],
                'epochs': plan_obj.config['training']['epochs'],
                'finite': True,
                'losses': {h: [0.2] * plan_obj.config['training']['epochs'] for h in plan_obj.active_heads},
                'updates': 10,
                'agreement': agreements,
                'weights_sha256': w_sha,
            }
            (fold_dir / f'{stem}.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
            for h in plan_obj.active_heads:
                selected_models[f'shared__{h}'].setdefault(str(f), []).append({
                    'seed': s,
                    'stem': stem,
                    'weights_sha256': w_sha,
                })

    pred_meta_path = run_dir / 'predictions.json'
    pred_meta = json.loads(pred_meta_path.read_text(encoding='utf-8'))
    pred_meta['selected_models'] = selected_models
    pred_meta_path.write_text(json.dumps(pred_meta, indent=2) + '\n', encoding='utf-8')


def _make_verdict_metrics(
    *,
    role_pooled: float = 0.705,
    role_baseline: float = 0.691,
    role_delta: float = 0.014,
    role_ci: tuple[float, float] = (0.002, 0.026),
    mark_overrides: dict[str, tuple[float, tuple[float, float]]] | None = None,
) -> dict:
    """Build synthetic pooled_3x_vs_mv76_shared comparison block for evaluate_verdict tests."""
    metrics: dict[str, dict] = {
        'shared__role': {
            'pooled': {'figure': role_pooled, 'interval': [role_pooled - 0.02, role_pooled + 0.02]},
            'baseline': {'figure': role_baseline, 'interval': [role_baseline - 0.02, role_baseline + 0.02]},
            'delta': {'figure': role_delta, 'interval': [role_ci[0], role_ci[1]]},
        },
    }
    overrides = mark_overrides or {}
    for m in d112r2x.D112_V3_MARKS:
        if m in overrides:
            m_pooled, m_d_ci = overrides[m]
        elif m in d112r2x.PASSING_MARKS:
            m_pooled, m_d_ci = 0.72, (-0.010, 0.012)
        else:
            m_pooled, m_d_ci = 0.45, (-0.050, 0.010)
        metrics[f'shared__{m}'] = {
            'pooled': {'figure': m_pooled, 'interval': [m_pooled - 0.03, m_pooled + 0.03]},
            'baseline': {'figure': m_pooled, 'interval': [m_pooled - 0.03, m_pooled + 0.03]},
            'delta': {'figure': 0.5 * (m_d_ci[0] + m_d_ci[1]), 'interval': [m_d_ci[0], m_d_ci[1]]},
        }
    return {'metrics': metrics}


class D112Pooled3xLargeRole2xRehearsalTests(unittest.TestCase):
    def test_build_config_role2x_weights_shared_only_and_fresh_disjoint_seeds(self):
        self.assertEqual(d112r2x.ROW, 'MV-80')
        self.assertEqual(d112r2x.GATE, 'd112_pooled_3x_large_role2x_rehearsal')
        self.assertEqual(d112r2x.OUT, Path('/work/embed-write/output/moves/mv80-r313'))
        self.assertEqual(d112r2x.MODERNBERT_LARGE_DIR, d112p3l.MODERNBERT_LARGE_DIR)
        self.assertEqual(d112r2x.MODERNBERT_LARGE_SHA256, d112p3l.MODERNBERT_LARGE_SHA256)
        self.assertEqual(d112r2x.ROLE_LOSS_WEIGHT, 2.0)
        self.assertEqual(d112r2x.TOTAL_MARK_LOSS_WEIGHT, 1.0)
        self.assertEqual(d112r2x.ARMS, ['shared'])
        self.assertEqual(d112r2x.SELECTED_LR, 5e-5)
        self.assertFalse(d112r2x.INCLUDE_HEADING_AND_PARA_MARKS)
        self.assertEqual(d112r2x.BASE_SEEDS, [80001, 80002, 80003])
        self.assertEqual(d112r2x.REPLACEMENT_SEEDS, [80004, 80005, 80006])
        self.assertEqual(
            d112r2x.STALL_RULE,
            {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3},
        )
        self.assertEqual(
            d112r2x.SUBSET_BOOTSTRAP_SEEDS,
            {
                'pooled_3x': 80100,
                'mv67_subset': 80100,
                'mv64_subset': 80200,
                'mv73_subset': 80300,
            },
        )

        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_3x_fixture(Path(td))
            cfg = d112r2x.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg, fx['mark_names'])

            lw = validated['heads']['loss_weights']
            self.assertEqual(lw['role'], 2.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 9.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 3.0, places=12)

            self.assertEqual(validated['arms'], ['shared'])
            self.assertFalse(validated['input']['include_heading_and_para_marks'])
            self.assertEqual(validated['training']['learning_rate'], 5e-5)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            self.assertEqual(validated['training']['sections_per_update'], 1)
            self.assertEqual(validated['training']['seeds'], [80001, 80002, 80003])
            self.assertEqual(validated['training']['replacement_seeds'], [80004, 80005, 80006])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 80100)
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
            )
            mv80_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | set(d112r2x.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            self.assertTrue(prior_seeds.isdisjoint(mv80_seeds))

    def test_end_to_end_freeze_plan_and_six_comparisons_with_non_eval_context_sentences(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            _add_non_eval_context_sentences(fx)

            out_mv80 = root / 'mv80'
            out_mv76 = root / 'mv76'
            out_mv75 = root / 'mv75'
            rec_mv80 = root / 'prereg_mv80.json'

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
            d112p3.freeze(out=out_mv75, record_path=None, **common)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res80 = d112r2x.freeze(
                    out=out_mv80,
                    record_path=rec_mv80,
                    expected_mv76_data_sha256=None,
                    **common,
                )

            # Strictly 7 Step 1 files in out_mv80
            expected_files = {
                'sections_compat.jsonl',
                'report_compat.json',
                'table_compat.jsonl',
                'slice_map.json',
                'config.json',
                'plan.json',
                'freeze.json',
            }
            self.assertEqual({p.name for p in out_mv80.iterdir()}, expected_files)

            # Byte-identical dataset & fold artifacts vs MV-76
            for name in ('sections_compat.jsonl', 'table_compat.jsonl', 'slice_map.json'):
                self.assertEqual(
                    (out_mv80 / name).read_bytes(),
                    (out_mv76 / name).read_bytes(),
                    f'{name} differs from MV-76',
                )

            # Zero fits, zero requests, $0.00 USD, 15 base fits / 30 max
            self.assertEqual(res80['row'], 'MV-80')
            self.assertEqual(res80['fits_run'], 0)
            self.assertEqual(res80['requests_sent'], 0)
            self.assertEqual(res80['cloud_spend_usd'], 0.0)
            self.assertEqual(res80['arms'], ['shared'])
            self.assertEqual(res80['planned_fits']['base_final'], 15)
            self.assertEqual(res80['planned_fits']['max_with_replacements'], 30)

            # Privacy guard on freeze + preregistration
            combined = '\n'.join([
                (out_mv80 / 'freeze.json').read_text(encoding='utf-8'),
                rec_mv80.read_text(encoding='utf-8'),
                json.dumps(res80, ensure_ascii=False),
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
            plan80, sha80 = mtm._planned(out_mv80)
            plan76, sha76 = mtm._planned(out_mv76)
            plan75, sha75 = mtm._planned(out_mv75)
            self.assertGreater(len(plan80.eval_mask), sum(plan80.eval_mask))
            self.assertEqual(len(plan80.eval_mask), len(plan76.eval_mask))

            _write_shared_fold_models_and_predictions(
                out_mv80, plan80, sha80, accuracy=0.98, seed=81, train_agreement=0.90
            )
            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.65, seed=82)
            _write_predictions_pair(out_mv75, plan75, sha75, accuracy=0.50, seed=83)

            cmp_path = root / 'mv80_compare.json'
            cmp_res = d112r2x.compare(
                pooled_dir=out_mv80,
                mv76_dir=out_mv76,
                mv75_dir=out_mv75,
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

            # Verify all 6 comparisons are present
            expected_comparisons = {
                'pooled_3x_vs_mv76_shared',
                'pooled_3x_role_vs_mv76_only_role',
                'pooled_3x_vs_mv75_shared',
                'mv67_subset_vs_mv76',
                'mv64_subset_vs_mv76',
                'mv73_subset_vs_mv76',
            }
            self.assertEqual(set(cmp_res['comparisons'].keys()), expected_comparisons)

            # Shared-vs-shared comparisons have exactly the 10 shared__* heads
            expected_shared_heads = {'shared__role', *(f'shared__{m}' for m in fx['mark_names'])}
            for key, expected_seed in (
                ('pooled_3x_vs_mv76_shared', 80100),
                ('pooled_3x_vs_mv75_shared', 80100),
                ('mv67_subset_vs_mv76', 80100),
                ('mv64_subset_vs_mv76', 80200),
                ('mv73_subset_vs_mv76', 80300),
            ):
                blk = cmp_res['comparisons'][key]
                self.assertTrue(blk['folds_identical'])
                self.assertEqual(blk['bootstrap_seed'], expected_seed)
                self.assertEqual(set(blk['metrics'].keys()), expected_shared_heads)
                self.assertGreater(blk['metrics']['shared__role']['delta']['figure'], 0.0)

            # Verify pooled_3x_vs_mv76_shared exact bootstrap math against independent recomputation
            slice_entries = json.loads((out_mv80 / 'slice_map.json').read_text(encoding='utf-8'))['entries']
            idx80 = d112p._plan_key_to_index(plan80)
            idx76 = d112p._plan_key_to_index(plan76)
            eval_docs, eval_truth, p_idx, b_idx = [], [], [], []
            for k_str in slice_entries:
                doc, sec, sent_s = k_str.split('\t')
                key = (doc, sec, int(sent_s))
                g80, g76 = idx80[key], idx76[key]
                if not plan80.eval_mask[g80]:
                    continue
                t80, t76 = plan80.truth['role'][g80], plan76.truth['role'][g76]
                if t80 is None or t76 is None:
                    continue
                eval_docs.append(doc)
                eval_truth.append(t80)
                p_idx.append(g80)
                b_idx.append(g76)
            with (
                np.load(out_mv80 / 'predictions.npz') as npz80,
                np.load(out_mv76 / 'predictions.npz') as npz76,
            ):
                p_preds = mtm._predicted_classes(npz80['shared__role'][:, p_idx, :].mean(axis=0), plan80.head_classes['role'])
                b_shared_preds = mtm._predicted_classes(npz76['shared__role'][:, b_idx, :].mean(axis=0), plan76.head_classes['role'])
                b_only_preds = mtm._predicted_classes(npz76['only:role__role'][:, b_idx, :].mean(axis=0), plan76.head_classes['role'])

            indep_shared = _independent_paired_bootstrap(eval_docs, p_preds, b_shared_preds, eval_truth, draws=120, seed=80100)
            p_cmp = cmp_res['comparisons']['pooled_3x_vs_mv76_shared']['metrics']['shared__role']
            for field in ('pooled', 'baseline', 'delta'):
                self.assertAlmostEqual(p_cmp[field]['figure'], indep_shared[field]['figure'], places=12)
                self.assertAlmostEqual(p_cmp[field]['interval'][0], indep_shared[field]['interval'][0], places=12)
                self.assertAlmostEqual(p_cmp[field]['interval'][1], indep_shared[field]['interval'][1], places=12)

            # Verify pooled_3x_role_vs_mv76_only_role exact math and interference margin check
            indep_only = _independent_paired_bootstrap(eval_docs, p_preds, b_only_preds, eval_truth, draws=120, seed=80100)
            only_blk = cmp_res['comparisons']['pooled_3x_role_vs_mv76_only_role']
            self.assertTrue(only_blk['folds_identical'])
            self.assertEqual(only_blk['bootstrap_seed'], 80100)
            self.assertEqual(only_blk['agreed_role_sentences'], len(eval_docs))
            self.assertAlmostEqual(only_blk['pooled']['figure'], indep_only['pooled']['figure'], places=12)
            self.assertAlmostEqual(only_blk['baseline']['figure'], indep_only['baseline']['figure'], places=12)
            d_only = only_blk['D_vs_mv76_only_role']
            self.assertAlmostEqual(d_only['figure'], indep_only['delta']['figure'], places=12)
            self.assertAlmostEqual(d_only['interval'][0], indep_only['delta']['interval'][0], places=12)
            self.assertAlmostEqual(d_only['interval'][1], indep_only['delta']['interval'][1], places=12)
            self.assertEqual(d_only['margin'], 0.02)
            self.assertFalse(d_only['costs_more_than_margin'])

            # Verdict is populated and valid
            self.assertIn(
                cmp_res['verdict']['verdict'],
                {'adopt_role2x_for_5x', 'neutral_keep_mv76_1to1', 'reject_role2x_keep_mv76_1to1'},
            )

    def test_evaluate_verdict_exhaustive_branches(self):
        # 1a. adopt_role2x_for_5x via role_delta_ci_lo > 0.0 (even if mv80_shared_role < 0.70)
        v_adopt_ci = d112r2x.evaluate_verdict(
            _make_verdict_metrics(role_pooled=0.698, role_baseline=0.691, role_delta=0.007, role_ci=(0.001, 0.015))
        )
        self.assertEqual(v_adopt_ci['verdict'], 'adopt_role2x_for_5x')
        self.assertTrue(v_adopt_ci['marks_safe'])

        # 1b. adopt_role2x_for_5x via mv80_shared_role >= 0.70 and role_delta > 0.0 (even if ci_lo <= 0.0)
        v_adopt_pt = d112r2x.evaluate_verdict(
            _make_verdict_metrics(role_pooled=0.701, role_baseline=0.691, role_delta=0.010, role_ci=(-0.003, 0.022))
        )
        self.assertEqual(v_adopt_pt['verdict'], 'adopt_role2x_for_5x')
        self.assertTrue(v_adopt_pt['marks_safe'])

        # 2. neutral_keep_mv76_1to1: marks_safe, role_delta_ci_hi >= -0.01, does not trigger adopt
        v_neutral = d112r2x.evaluate_verdict(
            _make_verdict_metrics(role_pooled=0.694, role_baseline=0.691, role_delta=0.003, role_ci=(-0.008, 0.012))
        )
        self.assertEqual(v_neutral['verdict'], 'neutral_keep_mv76_1to1')
        self.assertTrue(v_neutral['marks_safe'])

        # 3a. reject_role2x_keep_mv76_1to1 via passing-mark kappa < 0.60
        v_rej_mark_floor = d112r2x.evaluate_verdict(
            _make_verdict_metrics(
                role_pooled=0.715,
                role_delta=0.024,
                role_ci=(0.010, 0.038),
                mark_overrides={'hedged': (0.595, (-0.010, 0.005))},
            )
        )
        self.assertEqual(v_rej_mark_floor['verdict'], 'reject_role2x_keep_mv76_1to1')
        self.assertFalse(v_rej_mark_floor['marks_safe'])
        self.assertIn('hedged', v_rej_mark_floor['unsafe_marks'])

        # 3b. reject_role2x_keep_mv76_1to1 via passing-mark delta_ci_hi < -0.02
        v_rej_mark_drop = d112r2x.evaluate_verdict(
            _make_verdict_metrics(
                role_pooled=0.715,
                role_delta=0.024,
                role_ci=(0.010, 0.038),
                mark_overrides={'comparative_or_contrastive': (0.650, (-0.045, -0.021))},
            )
        )
        self.assertEqual(v_rej_mark_drop['verdict'], 'reject_role2x_keep_mv76_1to1')
        self.assertFalse(v_rej_mark_drop['marks_safe'])
        self.assertIn('comparative_or_contrastive', v_rej_mark_drop['unsafe_marks'])

        # 3c. reject_role2x_keep_mv76_1to1 via role drop (role_delta_ci_hi < -0.01) even when marks_safe
        v_rej_role_drop = d112r2x.evaluate_verdict(
            _make_verdict_metrics(role_pooled=0.670, role_baseline=0.691, role_delta=-0.021, role_ci=(-0.035, -0.011))
        )
        self.assertEqual(v_rej_role_drop['verdict'], 'reject_role2x_keep_mv76_1to1')
        self.assertTrue(v_rej_role_drop['marks_safe'])

    def test_shared_train_floor_refuses_below_060_and_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv80 = root / 'mv80'
            out_mv76 = root / 'mv76'
            out_mv75 = root / 'mv75'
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
            d112r2x.freeze(out=out_mv80, record_path=None, expected_mv76_data_sha256=None, **common)
            d112p3l.freeze(out=out_mv76, record_path=None, **common)
            d112p3.freeze(out=out_mv75, record_path=None, **common)

            plan80, sha80 = mtm._planned(out_mv80)
            plan76, sha76 = mtm._planned(out_mv76)
            plan75, sha75 = mtm._planned(out_mv75)
            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.70, seed=91)
            _write_predictions_pair(out_mv75, plan75, sha75, accuracy=0.60, seed=92)

            # Fail when one selected shared model has train agreement < 0.60
            _write_shared_fold_models_and_predictions(
                out_mv80,
                plan80,
                sha80,
                accuracy=0.90,
                seed=90,
                train_agreement=0.85,
                override_agreement=(0, 80001, 'role', 0.59),
            )
            with self.assertRaises(SystemExit) as ctx:
                d112r2x.compare(
                    pooled_dir=out_mv80,
                    mv76_dir=out_mv76,
                    mv75_dir=out_mv75,
                    bootstrap_draws=40,
                )
            self.assertIn('train_floor', str(ctx.exception).lower())

            # Fail when one selected shared model has train agreement None
            _write_shared_fold_models_and_predictions(
                out_mv80,
                plan80,
                sha80,
                accuracy=0.90,
                seed=90,
                train_agreement=0.85,
                override_agreement=(1, 80002, 'hedged', None),
            )
            with self.assertRaises(SystemExit) as ctx2:
                d112r2x.compare(
                    pooled_dir=out_mv80,
                    mv76_dir=out_mv76,
                    mv75_dir=out_mv75,
                    bootstrap_draws=40,
                )
            self.assertIn('train_floor', str(ctx2.exception).lower())

    def test_negative_overlap_tamper_and_incomplete_predictions_refusals(self):
        # MV-33 doc overlap refusal
        with tempfile.TemporaryDirectory() as td:
            fx_ov = _make_synthetic_3x_fixture(Path(td), inject_mv33_overlap_doc=True)
            with self.assertRaises(SystemExit) as ctx:
                d112r2x.verify_inputs(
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
            out_mv80 = root / 'mv80'
            out_mv76 = root / 'mv76'
            out_mv75 = root / 'mv75'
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
            d112r2x.freeze(out=out_mv80, record_path=None, expected_mv76_data_sha256=None, **common)
            d112p3l.freeze(out=out_mv76, record_path=None, **common)
            d112p3.freeze(out=out_mv75, record_path=None, **common)

            plan80, sha80 = mtm._planned(out_mv80)
            plan76, sha76 = mtm._planned(out_mv76)
            plan75, sha75 = mtm._planned(out_mv75)
            _write_shared_fold_models_and_predictions(out_mv80, plan80, sha80, accuracy=0.90, seed=95)
            _write_predictions_pair(out_mv76, plan76, sha76, accuracy=0.70, seed=96)
            _write_predictions_pair(out_mv75, plan75, sha75, accuracy=0.60, seed=97)

            meta_path = out_mv76 / 'predictions.json'
            orig_meta = meta_path.read_text(encoding='utf-8')
            tampered = json.loads(orig_meta)
            tampered['predictions_sha256'] = '0' * 64
            meta_path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx_t:
                d112r2x.compare(pooled_dir=out_mv80, mv76_dir=out_mv76, mv75_dir=out_mv75, bootstrap_draws=30)
            self.assertIn('predictions.json', str(ctx_t.exception).lower())

            incomplete = json.loads(orig_meta)
            incomplete['complete'] = False
            meta_path.write_text(json.dumps(incomplete), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx_i:
                d112r2x.compare(pooled_dir=out_mv80, mv76_dir=out_mv76, mv75_dir=out_mv75, bootstrap_draws=30)
            self.assertIn('complete', str(ctx_i.exception).lower())

    def test_cli_freeze_and_compare_forward_arguments(self):
        fake_freeze = {'row': 'MV-80', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112r2x, 'freeze', return_value=fake_freeze) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112r2x.main(['freeze', '--out', '/tmp/mv80-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv64_dir=d112r2x.MV64_DIR,
            mv67_dir=d112r2x.MV67_DIR,
            mv73_dir=d112r2x.MV73_DIR,
            out=Path('/tmp/mv80-cli-smoke'),
            record_path=d112r2x.RECORD,
            model_dir=d112r2x.MODERNBERT_LARGE_DIR,
            mv33_dir=d112r2x.MV33_DIR,
            mv69_table_compat_path=d112r2x.MV69_DIR / 'table_compat.jsonl',
            mv74_table_compat_path=d112r2x.MV74_DIR / 'table_compat.jsonl',
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_freeze)

        fake_cmp = {'row': 'MV-80', 'comparisons': {}}
        buf2 = io.StringIO()
        with mock.patch.object(d112r2x, 'compare', return_value=fake_cmp) as m_cmp:
            with contextlib.redirect_stdout(buf2):
                rc2 = d112r2x.main([
                    'compare',
                    '--out', '/tmp/mv80-cli-smoke',
                    '--mv76-dir', '/tmp/mv76-cli-smoke',
                    '--mv75-dir', '/tmp/mv75-cli-smoke',
                    '--write', '/tmp/mv80-cmp.json',
                ])
        self.assertEqual(rc2, 0)
        m_cmp.assert_called_once_with(
            pooled_dir=Path('/tmp/mv80-cli-smoke'),
            mv76_dir=Path('/tmp/mv76-cli-smoke'),
            mv75_dir=Path('/tmp/mv75-cli-smoke'),
            bootstrap_draws=2000,
            out_path=Path('/tmp/mv80-cmp.json'),
        )
        self.assertEqual(json.loads(buf2.getvalue()), fake_cmp)


if __name__ == '__main__':
    unittest.main()
