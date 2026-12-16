"""Tests-first unit suite for MV-79 Step 1 (experiments/d112_mark_threshold_calibration.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-75 / MV-76 fixtures carrying distinct private sentinel strings to verify:
- pinned constants, 35-point threshold grid, bootstrap seeds (79100+h_idx / 79200+h_idx),
  and all 12 upstream SHA-256 constants,
- strict nested-CV zero-leakage invariant (perturbing held-out fold k probabilities or
  targets NEVER changes t_{h,k}),
- deterministic tie-breaking (smallest |t - 0.50|, then largest t, within 1e-12; fallback
  to 0.50 if all grid kappas are NaN),
- paired document-cluster bootstrap parity against independent move_tagger_multi._bootstrap_ci
  + moves_inventory.kappa recomputation,
- synthetic exactness of ROC-AUC, PR-AUC (average precision), Brier score, 10-bin ECE,
  and precision/recall/F1 (including ties and degenerate classes),
- pre-registered decision rule classification across all rare-mark and passing-mark branches,
- negative tamper checks refusing mismatched SHA-256, incomplete predictions.json,
  cross-run misalignment, tampered freeze/preregistration, and results.json parity failure,
- strict D-034 zero-data-read test proving freeze() and verify_freeze() NEVER call np.load,
  write strictly 1 file (freeze.json) into out, and leak zero private sentinel tokens,
- end-to-end synthetic freeze -> verify-freeze -> run and CLI forwarding.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mark_threshold_calibration as d112cal
from experiments import move_tagger_multi as mtm
from experiments import moves_inventory as mi


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _make_synthetic_upstream_run(
    run_dir: Path,
    *,
    run_name: str,
    seed_offset: int,
    n_folds: int = 5,
    docs_per_fold: int = 2,
    sents_per_doc: int = 12,
    context_sents_per_doc: int = 3,
    marks: tuple[str, ...] = d112cal.D112_V3_MARKS,
    shared_table_rows: list[dict] | None = None,
    shared_sections_rows: list[dict] | None = None,
    shared_slice_entries: dict[str, str] | None = None,
) -> dict:
    """Create a self-consistent synthetic MV-75/MV-76 run directory with tiny encoder."""
    run_dir.mkdir(parents=True, exist_ok=True)
    roles = ['report_finding_or_observation', 'provide_background_or_context', 'other']
    rng = np.random.default_rng(9000 + seed_offset)

    if shared_table_rows is None or shared_sections_rows is None or shared_slice_entries is None:
        shared_table_rows = []
        shared_sections_rows = []
        shared_slice_entries = {}
        slice_cycle = ('mv67', 'mv64', 'mv73')
        doc_counter = 0
        total_per_doc = sents_per_doc + context_sents_per_doc
        for f in range(n_folds):
            for d_in_f in range(docs_per_fold):
                doc_id = f'PRIVATE_DOC_SENTINEL_{doc_counter:03d}'
                sec_id = f'PRIVATE_SEC_SENTINEL_{doc_counter:03d}'
                area = 'computing' if doc_counter % 2 == 0 else 'physics'
                frame = [f'Synthetic sentence {s} of doc {doc_counter}.' for s in range(total_per_doc)]
                shared_sections_rows.append({
                    'doc': doc_id,
                    'section': sec_id,
                    'area': area,
                    'use': 'main',
                    'heading': f'PRIVATE_HEADING_{doc_counter:03d}',
                    'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
                })
                for s in range(total_per_doc):
                    is_eval = s < sents_per_doc
                    marks_obj = {}
                    for m_idx, m in enumerate(marks):
                        # Make rare marks rarer and passing marks moderate
                        if m == 'boosted':
                            is_yes = (s == 0 and d_in_f == 0)
                        elif m == 'scope_or_limitation':
                            is_yes = (s in (0, 1))
                        else:
                            is_yes = ((s + m_idx + doc_counter) % 3 == 0)
                        ans = 'yes' if is_yes else 'no'
                        # Leave one disagreed row per doc on hedged to exercise eval filtering
                        if m == 'hedged' and s == sents_per_doc - 1:
                            marks_obj[m] = {'A': 'yes', 'B': 'no', 'soft': 0.5}
                        else:
                            marks_obj[m] = {'A': ans, 'B': ans, 'soft': 1.0 if is_yes else 0.0}
                    shared_table_rows.append({
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': s,
                        'area': area,
                        'use': 'main',
                        'counts': is_eval,
                        'top_up': [],
                        'fold': f,
                        'role': {'A': 'report_finding_or_observation', 'B': 'report_finding_or_observation',
                                 'soft': {'report_finding_or_observation': 1.0}},
                        'marks': marks_obj,
                    })
                    # Non-eval context sentences (counts=False) are omitted from slice_map.json,
                    # mirroring real audited MV-75/MV-76 where 1,091 context sentences are absent.
                    if is_eval:
                        shared_slice_entries[f'{doc_id}\t{sec_id}\t{s}'] = slice_cycle[s % 3]
                doc_counter += 1

    table_path = run_dir / 'table_compat.jsonl'
    sections_path = run_dir / 'sections_compat.jsonl'
    report_path = run_dir / 'report_compat.json'
    config_path = run_dir / 'config.json'
    slice_map_path = run_dir / 'slice_map.json'

    table_path.write_text(
        ''.join(json.dumps(r) + '\n' for r in shared_table_rows), encoding='utf-8'
    )
    sections_path.write_text(
        ''.join(json.dumps(r) + '\n' for r in shared_sections_rows), encoding='utf-8'
    )
    mtm._atomic_json(slice_map_path, {'entries': shared_slice_entries})
    mtm._atomic_json(report_path, {
        'roles': roles,
        'marks': list(marks),
        'table_sha256': _sha256_file(table_path),
    })

    active = ['role', *marks]
    cfg = {
        'encoder': {'kind': 'tiny', 'precision': 'fp32', 'vocab_size': 64, 'hidden_size': 16,
                    'num_layers': 1, 'num_heads': 2},
        'input': {'max_tokens': 256, 'include_heading_and_para_marks': False},
        'heads': {
            'active': active,
            'skip_marks': [],
            'loss_weights': {'role': 1.0, **{m: 1.0 / len(marks) for m in marks}},
        },
        'top_up_in_train': False,
        'arms': ['shared', 'only:role'],
        'training': {
            'learning_rate': 1e-4,
            'epochs': 2,
            'warmup_share': 0.1,
            'sections_per_update': 1,
            'weight_decay': 0.01,
            'betas': [0.9, 0.999],
            'epsilon': 1e-8,
            'clip_grad_norm': 1.0,
            'dropout': 0.1,
            'seeds': [101 + seed_offset, 102 + seed_offset, 103 + seed_offset],
            'replacement_seeds': [201 + seed_offset],
        },
        'stall': {h: {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 1} for h in active},
        'evaluation': {
            'role_other_is_miss': False,
            'bars': {h: 0.60 for h in active},
            'margins': {h: 0.02 for h in active},
            'min_train_floor': 0.60,
            'bootstrap_draws': 50,
            'bootstrap_seed': 75100 + seed_offset,
        },
    }
    mtm._atomic_json(config_path, cfg)

    mtm.plan(
        {'table': table_path, 'sections': sections_path, 'report': report_path, 'config': config_path},
        run_dir,
    )
    plan_obj, plan_sha = mtm._planned(run_dir)
    n_sents = len(plan_obj.doc_of_sent)
    k_need = len(cfg['training']['seeds'])

    # Build synthetic predictions.npz: for rare marks, positives sit around p_yes ~ 0.30
    # and negatives around p_yes ~ 0.05 so threshold 0.50 fails while nested-CV threshold recovers!
    arrays: dict[str, np.ndarray] = {}
    role_probs = np.full((k_need, n_sents, len(roles)), 1.0 / len(roles), dtype=np.float64)
    arrays['shared__role'] = role_probs
    arrays['only:role__role'] = role_probs.copy()

    heads_results = {}
    for h_idx, m in enumerate(marks):
        arr = np.zeros((k_need, n_sents, 2), dtype=np.float64)
        for i in range(n_sents):
            truth = plan_obj.truth[m][i]
            is_pos = (truth == 'yes')
            if m in ('scope_or_limitation', 'boosted'):
                base_p = 0.32 if is_pos else 0.04
            else:
                base_p = 0.85 if is_pos else 0.10
            noise = rng.uniform(-0.03, 0.03, size=k_need)
            p_yes = np.clip(base_p + noise, 0.001, 0.999)
            arr[:, i, 1] = p_yes
            arr[:, i, 0] = 1.0 - p_yes
        arrays[f'shared__{m}'] = arr

        # Compute exact audited results.json figure matching move_tagger_multi.read
        eval_idx = [i for i, (em, t) in enumerate(zip(plan_obj.eval_mask, plan_obj.truth[m], strict=True))
                    if em and t is not None]
        truth_h = [plan_obj.truth[m][i] for i in eval_idx]
        docs_h = [plan_obj.doc_of_sent[i] for i in eval_idx]
        mean_p = arr[:, eval_idx, :].mean(axis=0)
        preds = mtm._predicted_classes(mean_p, ('no', 'yes'))
        fig = mi.kappa(preds, truth_h)
        heads_results[m] = {
            'arms': {
                'shared': {
                    'figure': float(fig) if math.isfinite(fig) else None,
                    'interval': [float(fig), float(fig)] if math.isfinite(fig) else [None, None],
                    'sentences': len(eval_idx),
                    'documents': len(set(docs_h)),
                    'bar': 0.60,
                    'meets_bar': bool(math.isfinite(fig) and fig >= 0.60),
                    'ci_meets_bar': False,
                },
            },
            'interference': {},
        }

    npz_path = run_dir / 'predictions.npz'
    np.savez(npz_path, **arrays)
    npz_sha = _sha256_file(npz_path)

    selected_models = {
        f'shared__{h}': {
            str(f): [{'seed': s, 'stem': f'shared-s{s}', 'weights_sha256': '0' * 64}
                     for s in cfg['training']['seeds']]
            for f in range(n_folds)
        }
        for h in active
    }
    pred_meta = {
        'plan_sha256': plan_sha,
        'predictions_sha256': npz_sha,
        'complete': True,
        'short': [],
        'nonfinite': [],
        'selected_models': selected_models,
        'seconds': 0.1,
        'precision': 'fp32',
        'card': 'cpu',
        'lease': None,
    }
    mtm._atomic_json(run_dir / 'predictions.json', pred_meta)

    results_doc = {
        'row': 'MV-58',
        'plan_sha256': plan_sha,
        'predictions_sha256': npz_sha,
        'complete': True,
        'short': [],
        'nonfinite': [],
        'models_trained': {'shared': n_folds * k_need, 'only:role': n_folds * k_need},
        'stalled': {},
        'train_floor': {'bar': 0.60, 'ok': True, 'failures': []},
        'heads': heads_results,
    }
    mtm._atomic_json(run_dir / 'results.json', results_doc)

    hashes = {fname: _sha256_file(run_dir / fname) for fname in d112cal.UPSTREAM_FILES}
    return {
        'dir': run_dir,
        'hashes': hashes,
        'table_rows': shared_table_rows,
        'sections_rows': shared_sections_rows,
        'slice_entries': shared_slice_entries,
        'plan_obj': plan_obj,
    }


def _make_synthetic_pair(root: Path) -> dict:
    mv75 = _make_synthetic_upstream_run(root / 'mv75-r313', run_name='mv75', seed_offset=0)
    mv76 = _make_synthetic_upstream_run(
        root / 'mv76-r313',
        run_name='mv76',
        seed_offset=100,
        shared_table_rows=mv75['table_rows'],
        shared_sections_rows=mv75['sections_rows'],
        shared_slice_entries=mv75['slice_entries'],
    )
    return {
        'mv75_dir': mv75['dir'],
        'mv76_dir': mv76['dir'],
        'mv75_sha256': mv75['hashes'],
        'mv76_sha256': mv76['hashes'],
        'expected_schema': {
            'documents': 10,
            'folds': 5,
            'eval_sentences': 120,
            'table_rows': 150,
            'marks': list(d112cal.D112_V3_MARKS),
        },
        'total_sentences': 150,
        'sentinels': {
            'PRIVATE_DOC_SENTINEL_000',
            'PRIVATE_SEC_SENTINEL_000',
            'PRIVATE_HEADING_000',
        },
    }


class D112MarkThresholdCalibrationTests(unittest.TestCase):
    def test_constants_grid_seeds_and_upstream_hashes(self):
        self.assertEqual(d112cal.ROW, 'MV-79')
        self.assertEqual(d112cal.GATE, 'd112_mark_threshold_calibration')
        self.assertEqual(d112cal.OUT, Path('/work/embed-write/output/moves/mv79-r313'))
        self.assertEqual(len(d112cal.THRESHOLD_GRID), 35)
        self.assertEqual(d112cal.THRESHOLD_GRID[0], 0.05)
        self.assertEqual(d112cal.THRESHOLD_GRID[-1], 0.9)
        self.assertEqual(
            d112cal.THRESHOLD_GRID,
            [round(0.05 + 0.025 * i, 4) for i in range(35)],
        )
        self.assertEqual(d112cal.BOOTSTRAP_DRAWS, 2000)
        self.assertEqual(d112cal.BOOTSTRAP_SEEDS, {'mv75': 79100, 'mv76': 79200})
        self.assertEqual(d112cal.RARE_MARKS, ('scope_or_limitation', 'boosted'))
        self.assertEqual(len(d112cal.PASSING_MARKS), 7)
        self.assertEqual(
            set(d112cal.RARE_MARKS) | set(d112cal.PASSING_MARKS),
            set(d112cal.D112_V3_MARKS),
        )
        self.assertEqual(set(d112cal.RARE_MARKS) & set(d112cal.PASSING_MARKS), set())
        self.assertEqual(len(d112cal.MV75_SHA256), 6)
        self.assertEqual(len(d112cal.MV76_SHA256), 6)
        self.assertEqual(
            d112cal.MV75_SHA256['predictions.npz'],
            'f04f4ce56100b52eea72f876616c4663075f654040006c1d3c04a2b658b8d034',
        )
        self.assertEqual(
            d112cal.MV76_SHA256['predictions.npz'],
            '953889f4c55d26aa885d51e3705255dc43614243cffb85fb08ee630d82478414',
        )

    def test_nested_cv_strict_zero_leakage(self):
        rng = np.random.default_rng(12345)
        n = 250
        folds = np.repeat(np.arange(5), n // 5)
        y_true = (rng.random(n) < 0.15).astype(np.int8)
        p_yes = np.where(y_true == 1, rng.uniform(0.25, 0.45, n), rng.uniform(0.01, 0.20, n))

        base_thresholds, base_pred = d112cal.nested_cv_calibrate(p_yes, y_true, folds, n_folds=5)
        self.assertEqual(len(base_thresholds), 5)
        self.assertEqual(base_pred.shape, (n,))

        # Perturb fold k's probabilities AND targets adversarially: t_{h,k} MUST NOT change!
        for k in range(5):
            p_pert = p_yes.copy()
            y_pert = y_true.copy()
            mask_k = (folds == k)
            p_pert[mask_k] = 1.0 - p_pert[mask_k]
            y_pert[mask_k] = 1 - y_pert[mask_k]

            pert_thresholds, _ = d112cal.nested_cv_calibrate(p_pert, y_pert, folds, n_folds=5)
            self.assertEqual(
                pert_thresholds[k],
                base_thresholds[k],
                f'Leakage detected: perturbing fold {k} altered t_{{h,{k}}}',
            )

    def test_deterministic_tie_breaking_and_nan_fallback(self):
        # Case 1: symmetric ties around 0.50 (e.g. positives at 0.70, negatives at 0.30)
        # Every threshold in [0.325, 0.700] achieves kappa == 1.0.
        # Closest to 0.50 is 0.50 itself -> selects 0.50.
        y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)
        p = np.array([0.30, 0.30, 0.30, 0.70, 0.70, 0.70], dtype=np.float64)
        self.assertEqual(d112cal.select_threshold(p, y), 0.5)

        # Case 2: exact tie on two points equidistant from 0.50: grid=[0.40, 0.60] -> picks larger 0.60
        self.assertEqual(d112cal.select_threshold(p, y, grid=[0.40, 0.60]), 0.60)

        # Case 3: closer to 0.50 wins over larger t: grid=[0.45, 0.60] -> |0.45-0.5|=0.05 < |0.60-0.5|=0.10 -> 0.45
        self.assertEqual(d112cal.select_threshold(p, y, grid=[0.45, 0.60]), 0.45)

        # Case 4: degenerate all-zero y_true where all thresholds predict 0 -> all kappas NaN -> fallback 0.50
        y_zero = np.zeros(10, dtype=np.int8)
        p_low = np.full(10, 0.01, dtype=np.float64)
        self.assertEqual(d112cal.select_threshold(p_low, y_zero), 0.5)

    def test_tie_breaking_all_16_symmetric_pairs_and_atol_boundary(self):
        # All 16 equidistant symmetric pairs around 0.50 in THRESHOLD_GRID
        # (including float64-asymmetric pairs (0.20, 0.80), (0.325, 0.675), (0.45, 0.55))
        # MUST deterministically choose the larger threshold regardless of grid order.
        grid_set = set(d112cal.THRESHOLD_GRID)
        symmetric_pairs = []
        for k in range(1, 17):
            t_lo = round(0.5 - 0.025 * k, 4)
            t_hi = round(0.5 + 0.025 * k, 4)
            self.assertIn(t_lo, grid_set)
            self.assertIn(t_hi, grid_set)
            symmetric_pairs.append((t_lo, t_hi))
        self.assertEqual(len(symmetric_pairs), 16)

        y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)
        p = np.array([0.01, 0.01, 0.01, 0.99, 0.99, 0.99], dtype=np.float64)
        for t_lo, t_hi in symmetric_pairs:
            self.assertEqual(
                d112cal.select_threshold(p, y, grid=[t_lo, t_hi]),
                t_hi,
                f'Symmetric pair ({t_lo}, {t_hi}) must pick larger threshold {t_hi}',
            )
            self.assertEqual(
                d112cal.select_threshold(p, y, grid=[t_hi, t_lo]),
                t_hi,
                f'Symmetric pair ({t_hi}, {t_lo}) must pick larger threshold {t_hi}',
            )

        # Explicit tie_atol=1e-12 boundary test:
        # Within 1e-12 of best kappa -> treated as tie -> picks closer to 0.50 (0.50 over 0.30).
        # Strictly outside 1e-12 -> not a tie -> picks strictly higher kappa (0.30).
        dummy_p = np.array([0.2, 0.8], dtype=np.float64)
        dummy_y = np.array([0, 1], dtype=np.int8)
        within_scores = iter([0.80, 0.80 - 5e-13])
        with mock.patch.object(d112cal, 'binary_kappa', side_effect=lambda *_: next(within_scores)):
            self.assertEqual(
                d112cal.select_threshold(dummy_p, dummy_y, grid=[0.30, 0.50], tie_atol=1e-12),
                0.50,
            )
        outside_scores = iter([0.80, 0.80 - 2e-12])
        with mock.patch.object(d112cal, 'binary_kappa', side_effect=lambda *_: next(outside_scores)):
            self.assertEqual(
                d112cal.select_threshold(dummy_p, dummy_y, grid=[0.30, 0.50], tie_atol=1e-12),
                0.30,
            )

    def test_paired_bootstrap_delta_parity_with_mtm_and_mi(self):
        rng = np.random.default_rng(42)
        docs = [f'doc_{i // 10:02d}' for i in range(100)]
        y_bin = (rng.random(100) < 0.25).astype(np.int8)
        p050_bin = (rng.random(100) < 0.15).astype(np.int8)
        poof_bin = np.where(rng.random(100) < 0.85, y_bin, 1 - y_bin).astype(np.int8)

        # Verify binary_kappa matches mi.kappa on weighted & unweighted
        truth_str = ['yes' if v else 'no' for v in y_bin]
        p050_str = ['yes' if v else 'no' for v in p050_bin]
        poof_str = ['yes' if v else 'no' for v in poof_bin]
        w = rng.integers(0, 4, size=100).astype(np.float64)
        self.assertAlmostEqual(d112cal.binary_kappa(poof_bin, y_bin), mi.kappa(poof_str, truth_str), places=14)
        self.assertAlmostEqual(d112cal.binary_kappa(poof_bin, y_bin, w), mi.kappa(poof_str, truth_str, w), places=14)

        # Independent recomputation via mtm._bootstrap_ci + mi.kappa
        def _ref_fn(weights):
            k0 = mi.kappa(p050_str, truth_str, weights)
            ko = mi.kappa(poof_str, truth_str, weights)
            return {'kappa_050': k0, 'kappa_oof': ko, 'delta': ko - k0}

        ref = mtm._bootstrap_ci(docs, 200, 79100, _ref_fn)
        got = d112cal.paired_bootstrap_kappa(docs, p050_bin, poof_bin, y_bin, draws=200, seed=79100)

        for key in ('kappa_050', 'kappa_oof', 'delta'):
            self.assertAlmostEqual(got[key]['figure'], ref[key]['figure'], places=14)
            self.assertAlmostEqual(got[key]['interval'][0], ref[key]['interval'][0], places=14)
            self.assertAlmostEqual(got[key]['interval'][1], ref[key]['interval'][1], places=14)
            self.assertEqual(got[key]['sentences'], 100)
            self.assertEqual(got[key]['documents'], 10)

    def test_threshold_free_and_classification_metrics_exactness(self):
        # Perfect separation
        y_perf = np.array([0, 0, 1, 1], dtype=np.int8)
        p_perf = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        self.assertAlmostEqual(d112cal.roc_auc_score(p_perf, y_perf), 1.0, places=14)
        self.assertAlmostEqual(d112cal.average_precision_score(p_perf, y_perf), 1.0, places=14)

        # Hand-verified case with tied scores:
        # scores: [0.9 (y=1), 0.5 (y=1), 0.5 (y=0), 0.1 (y=0)]
        # Mann-Whitney U: pos scores 0.9 beats 2 negs; pos 0.5 beats 1 neg and ties 1 neg (+0.5) -> U=3.5 / 4 = 0.875
        # Average precision:
        #   threshold 0.9: tp=1, fp=0 -> prec=1.0, rec=0.5 (d_rec=0.5)
        #   threshold 0.5: tp=2, fp=1 -> prec=2/3, rec=1.0 (d_rec=0.5)
        #   AP = 0.5 * 1.0 + 0.5 * (2/3) = 5/6
        y_tie = np.array([1, 1, 0, 0], dtype=np.int8)
        p_tie = np.array([0.9, 0.5, 0.5, 0.1], dtype=np.float64)
        self.assertAlmostEqual(d112cal.roc_auc_score(p_tie, y_tie), 0.875, places=14)
        self.assertAlmostEqual(d112cal.average_precision_score(p_tie, y_tie), 5.0 / 6.0, places=14)

        # Brier: ((0.1)^2 + (0.5)^2 + (0.5)^2 + (0.1)^2) / 4 = 0.52 / 4 = 0.13
        self.assertAlmostEqual(d112cal.brier_score(p_tie, y_tie), 0.13, places=14)

        # 10-bin ECE on [0.0, 1.0] inclusive of 1.0:
        # bins: [0.1 -> bin 1: y=0, p=0.1, diff=0.1], [0.5, 0.5 -> bin 5: mean y=0.5, mean p=0.5, diff=0.0],
        #       [0.9 -> bin 9: y=1, p=0.9, diff=0.1]
        # ECE = (1/4)*0.1 + (2/4)*0.0 + (1/4)*0.1 = 0.05
        self.assertAlmostEqual(d112cal.expected_calibration_error(p_tie, y_tie, n_bins=10), 0.05, places=14)

        # Boundary value p == 1.0 goes in last bin (bin 9)
        self.assertAlmostEqual(
            d112cal.expected_calibration_error(np.array([0.0, 1.0]), np.array([0, 1], dtype=np.int8), n_bins=10),
            0.0,
            places=14,
        )

        # Degenerate all-negative
        self.assertIsNone(d112cal.roc_auc_score(np.array([0.1, 0.2]), np.array([0, 0], dtype=np.int8)))
        self.assertIsNone(d112cal.average_precision_score(np.array([0.1, 0.2]), np.array([0, 0], dtype=np.int8)))

        # Classification metrics including zero predicted positives
        cm_zero = d112cal.classification_metrics(np.array([0, 0, 0], dtype=np.int8), np.array([1, 0, 0], dtype=np.int8))
        self.assertEqual((cm_zero['precision'], cm_zero['recall'], cm_zero['f1']), (0.0, 0.0, 0.0))
        cm_ok = d112cal.classification_metrics(np.array([1, 1, 0, 0], dtype=np.int8), np.array([1, 0, 1, 0], dtype=np.int8))
        self.assertAlmostEqual(cm_ok['precision'], 0.5, places=14)
        self.assertAlmostEqual(cm_ok['recall'], 0.5, places=14)
        self.assertAlmostEqual(cm_ok['f1'], 0.5, places=14)

    def test_decision_rules_all_branches(self):
        # Rare mark branches
        self.assertEqual(
            d112cal.classify_rare_mark(kappa_oof=0.65, delta_ci_lo=0.05),
            'threshold calibration recovers mark',
        )
        self.assertEqual(
            d112cal.classify_rare_mark(kappa_oof=0.60, delta_ci_lo=0.001),
            'threshold calibration recovers mark',
        )
        self.assertEqual(
            d112cal.classify_rare_mark(kappa_oof=0.55, delta_ci_lo=0.05),
            'partial gain, still below bar',
        )
        self.assertEqual(
            d112cal.classify_rare_mark(kappa_oof=0.65, delta_ci_lo=0.0),
            'threshold calibration does not recover mark',
        )
        self.assertEqual(
            d112cal.classify_rare_mark(kappa_oof=0.20, delta_ci_lo=-0.05),
            'threshold calibration does not recover mark',
        )

        # Passing marks: all safe
        safe_marks = {
            m: {'kappa_oof': {'figure': 0.75}, 'delta': {'interval': [-0.01, 0.02]}}
            for m in d112cal.PASSING_MARKS
        }
        verdict_safe = d112cal.classify_passing_marks(safe_marks)
        self.assertEqual(verdict_safe['verdict'], 'safe across passing marks')
        self.assertEqual(verdict_safe['dropped_below_bar'], [])
        self.assertEqual(verdict_safe['exceeded_regression_margin'], [])

        # Passing marks: one drops below 0.60
        drop_marks = {k: dict(v) for k, v in safe_marks.items()}
        drop_marks['hedged'] = {'kappa_oof': {'figure': 0.59}, 'delta': {'interval': [-0.03, 0.01]}}
        verdict_drop = d112cal.classify_passing_marks(drop_marks)
        self.assertEqual(verdict_drop['verdict'], 'regression detected on passing marks')
        self.assertEqual(verdict_drop['dropped_below_bar'], ['hedged'])

        # Passing marks: one has delta_ci_hi < -0.02
        reg_marks = {k: dict(v) for k, v in safe_marks.items()}
        reg_marks['quantified'] = {'kappa_oof': {'figure': 0.80}, 'delta': {'interval': [-0.05, -0.021]}}
        verdict_reg = d112cal.classify_passing_marks(reg_marks)
        self.assertEqual(verdict_reg['verdict'], 'regression detected on passing marks')
        self.assertEqual(verdict_reg['exceeded_regression_margin'], ['quantified'])

    def test_freeze_zero_data_read_verify_freeze_and_synthetic_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pair(root)
            out_dir = root / 'mv79-out'
            record_path = root / 'prereg.json'

            # STRICT D-034: freeze() and verify_freeze() MUST NEVER call np.load!
            def _forbid_np_load(*args, **kwargs):
                raise AssertionError('D-034 violation: Step 1 freeze/verify-freeze must never call np.load')

            with mock.patch.object(np, 'load', side_effect=_forbid_np_load):
                summary = d112cal.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    out=out_dir,
                    record_path=record_path,
                    expected_mv75_sha256=fx['mv75_sha256'],
                    expected_mv76_sha256=fx['mv76_sha256'],
                    expected_schema=fx['expected_schema'],
                )
                verified = d112cal.verify_freeze(
                    out=out_dir,
                    record_path=record_path,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    expected_schema=fx['expected_schema'],
                )

            self.assertEqual(verified['ok'], True)
            # Strictly 1 file in out_dir after Step 1 freeze
            self.assertEqual([p.name for p in out_dir.iterdir()], ['freeze.json'])
            self.assertEqual(summary['calibration_scores_computed'], 0)
            self.assertIs(summary['predictions_npz_loaded'], False)
            self.assertEqual(summary['fits_run'], 0)
            self.assertEqual(summary['requests_sent'], 0)
            self.assertEqual(summary['cloud_spend_usd'], 0.0)

            # Zero private sentinel leaks in freeze.json and preregistration JSON
            freeze_text = (out_dir / 'freeze.json').read_text(encoding='utf-8')
            prereg_text = record_path.read_text(encoding='utf-8')
            for tok in fx['sentinels']:
                self.assertNotIn(tok, freeze_text)
                self.assertNotIn(tok, prereg_text)

            # End-to-end synthetic Step 2 run()
            run_res = d112cal.run(
                out=out_dir,
                record_path=record_path,
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                expected_schema=fx['expected_schema'],
                bootstrap_draws=100,
            )
            self.assertTrue((out_dir / 'calibration_results.json').is_file())
            cal_text = (out_dir / 'calibration_results.json').read_text(encoding='utf-8')
            for tok in fx['sentinels']:
                self.assertNotIn(tok, cal_text)

            for run_name in ('mv75', 'mv76'):
                r_block = run_res['runs'][run_name]
                self.assertEqual(set(r_block['marks'].keys()), set(d112cal.D112_V3_MARKS))
                for mark in d112cal.D112_V3_MARKS:
                    m_block = r_block['marks'][mark]
                    self.assertLessEqual(m_block['kappa_050_parity']['abs_diff'], 1e-12)
                    self.assertEqual(len(m_block['fold_thresholds']['values']), 5)
                    self.assertEqual(set(m_block['slices'].keys()), {'mv67', 'mv64', 'mv73'})
                # On our synthetic data, rare marks have p_yes ~ 0.32 for positives and ~0.04 for negatives,
                # so nested-CV threshold calibration MUST recover both rare marks!
                for rare in d112cal.RARE_MARKS:
                    self.assertEqual(
                        r_block['decisions']['rare_marks'][rare]['verdict'],
                        'threshold calibration recovers mark',
                    )
                self.assertEqual(
                    r_block['decisions']['passing_marks']['verdict'],
                    'safe across passing marks',
                )

    def test_negative_tamper_and_incomplete_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pair(root)

            # 1. Tampered SHA-256 on predictions.npz
            bad_sha = dict(fx['mv75_sha256'])
            bad_sha['predictions.npz'] = '0' * 64
            with self.assertRaises(SystemExit):
                d112cal.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    out=root / 'out1',
                    record_path=root / 'prereg1.json',
                    expected_mv75_sha256=bad_sha,
                    expected_mv76_sha256=fx['mv76_sha256'],
                    expected_schema=fx['expected_schema'],
                )

            # 2. Incomplete predictions.json
            pred_path = fx['mv76_dir'] / 'predictions.json'
            orig_pred = json.loads(pred_path.read_text(encoding='utf-8'))
            bad_pred = dict(orig_pred, complete=False)
            mtm._atomic_json(pred_path, bad_pred)
            bad_mv76_sha = dict(fx['mv76_sha256'])
            bad_mv76_sha['predictions.json'] = _sha256_file(pred_path)
            with self.assertRaises(SystemExit):
                d112cal.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    out=root / 'out2',
                    record_path=root / 'prereg2.json',
                    expected_mv75_sha256=fx['mv75_sha256'],
                    expected_mv76_sha256=bad_mv76_sha,
                    expected_schema=fx['expected_schema'],
                )
            # Restore valid predictions.json
            mtm._atomic_json(pred_path, orig_pred)

            # 3. Valid freeze, then tamper freeze.json -> verify_freeze refuses
            out_ok = root / 'out_ok'
            rec_ok = root / 'prereg_ok.json'
            d112cal.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                out=out_ok,
                record_path=rec_ok,
                expected_mv75_sha256=fx['mv75_sha256'],
                expected_mv76_sha256=fx['mv76_sha256'],
                expected_schema=fx['expected_schema'],
            )
            frz_path = out_ok / 'freeze.json'
            frz_obj = json.loads(frz_path.read_text(encoding='utf-8'))
            frz_obj['fits_run'] = 999
            mtm._atomic_json(frz_path, frz_obj)
            with self.assertRaises(SystemExit):
                d112cal.verify_freeze(
                    out=out_ok,
                    record_path=rec_ok,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    expected_schema=fx['expected_schema'],
                )

            # 4. Run refuses if results.json kappa_050 does not match recomputed kappa_050 within 1e-12
            res_path = fx['mv75_dir'] / 'results.json'
            orig_res = json.loads(res_path.read_text(encoding='utf-8'))
            bad_res = json.loads(json.dumps(orig_res))
            bad_res['heads']['hedged']['arms']['shared']['figure'] = 0.012345
            mtm._atomic_json(res_path, bad_res)
            bad_mv75_sha = dict(fx['mv75_sha256'])
            bad_mv75_sha['results.json'] = _sha256_file(res_path)
            out_par = root / 'out_par'
            rec_par = root / 'rec_par.json'
            d112cal.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                out=out_par,
                record_path=rec_par,
                expected_mv75_sha256=bad_mv75_sha,
                expected_mv76_sha256=fx['mv76_sha256'],
                expected_schema=fx['expected_schema'],
            )
            with self.assertRaises(SystemExit):
                d112cal.run(
                    out=out_par,
                    record_path=rec_par,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    expected_schema=fx['expected_schema'],
                    bootstrap_draws=20,
                )
            mtm._atomic_json(res_path, orig_res)

            # 5. Freeze and verify_freeze refuse mismatched eval key in slice_map.json (same length, zero np.load)
            slice_path_75 = fx['mv75_dir'] / 'slice_map.json'
            slice_path_76 = fx['mv76_dir'] / 'slice_map.json'
            orig_slice = json.loads(slice_path_75.read_text(encoding='utf-8'))
            bad_entries = dict(orig_slice['entries'])
            dropped_key = next(iter(bad_entries))
            bad_entries['PRIVATE_DOC_SENTINEL_000\tPRIVATE_SEC_SENTINEL_000\t14'] = bad_entries.pop(dropped_key)
            mtm._atomic_json(slice_path_75, {'entries': bad_entries})
            mtm._atomic_json(slice_path_76, {'entries': bad_entries})
            bad_slice_sha = _sha256_file(slice_path_75)
            bad_75_sha = dict(fx['mv75_sha256'], **{'slice_map.json': bad_slice_sha})
            bad_76_sha = dict(fx['mv76_sha256'], **{'slice_map.json': bad_slice_sha})

            def _forbid_np_load(*args, **kwargs):
                raise AssertionError('D-034 violation: np.load called during freeze/verify-freeze')

            with mock.patch.object(np, 'load', side_effect=_forbid_np_load):
                with self.assertRaises(SystemExit) as ctx:
                    d112cal.freeze(
                        mv75_dir=fx['mv75_dir'],
                        mv76_dir=fx['mv76_dir'],
                        out=root / 'out_bad_slice',
                        record_path=root / 'rec_bad_slice.json',
                        expected_mv75_sha256=bad_75_sha,
                        expected_mv76_sha256=bad_76_sha,
                        expected_schema=fx['expected_schema'],
                    )
                self.assertIn('slice_map.json', str(ctx.exception))
            mtm._atomic_json(slice_path_75, orig_slice)
            mtm._atomic_json(slice_path_76, orig_slice)

    def test_cli_freeze_verify_freeze_and_run_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / 'cli_out'
            rec_path = root / 'cli_rec.json'
            with mock.patch.object(d112cal, 'freeze', return_value={'ok': 'freeze'}) as m_f:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = d112cal.main(['freeze', '--out', str(out_dir), '--record', str(rec_path)])
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(buf.getvalue()), {'ok': 'freeze'})
                m_f.assert_called_once()

            with mock.patch.object(d112cal, 'verify_freeze', return_value={'ok': True}) as m_v:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = d112cal.main(['verify-freeze', '--out', str(out_dir), '--record', str(rec_path)])
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(buf.getvalue()), {'ok': True})
                m_v.assert_called_once()

            with mock.patch.object(d112cal, 'run', return_value={'ok': 'run'}) as m_r:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = d112cal.main(['run', '--out', str(out_dir), '--record', str(rec_path)])
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(buf.getvalue()), {'ok': 'run'})
                m_r.assert_called_once()


if __name__ == '__main__':
    unittest.main()
