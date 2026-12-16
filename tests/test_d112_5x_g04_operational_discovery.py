"""Unit tests for MV-90 (D-112 5x MV-84 full 10-head G-04 operational discovery)."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_5x_g04_operational_discovery as op

ROLES = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
    'other',
]
MARKS = [
    'hedged',
    'boosted',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'scope_or_limitation',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
]
PASSING_MARKS = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


def _make_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _make_sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _build_synthetic_fixture(root: Path, *, seed: int = 90) -> dict:
    """Build a complete self-consistent synthetic mv84/mv76/mv75/mv33 tree."""
    rng = np.random.default_rng(seed)
    mv84_dir = root / 'mv84'
    mv76_dir = root / 'mv76'
    mv75_dir = root / 'mv75'
    mv33_dir = root / 'mv33'
    for d_path in (mv84_dir, mv76_dir, mv75_dir, mv33_dir):
        d_path.mkdir(parents=True, exist_ok=True)
    _write_jsonl(mv33_dir / 'sections.jsonl', [{'doc': 'mv33_holdout_doc_0', 'section': 's0'}])

    # 10 docs across 5 folds (2 docs per fold).
    # Each doc has sec_3x (10 eval sents out of 12 context sents) in mv76 & mv84,
    # plus sec_5x_extra (6 eval sents out of 8 context sents) in mv84 only.
    docs_by_fold = {f: [f'doc_{f}_{j}' for j in range(2)] for f in range(5)}

    mv76_secs: list[dict] = []
    mv76_tbl: list[dict] = []
    mv76_eval_indices: list[int] = []
    mv76_role_y: list[int | None] = []
    mv76_mark_y: dict[str, list[int | None]] = {m: [] for m in MARKS}

    mv84_secs: list[dict] = []
    mv84_tbl: list[dict] = []
    mv84_eval_indices: list[int] = []
    mv84_role_y: list[int | None] = []
    mv84_mark_y: dict[str, list[int | None]] = {m: [] for m in MARKS}
    slice_entries: dict[str, str] = {}

    cur76 = 0
    cur84 = 0
    for f in range(5):
        for j, d in enumerate(docs_by_fold[f]):
            # 1) Shared 3x section
            sec3 = 'sec_3x_0'
            sec3_obj = {
                'doc': d,
                'section': sec3,
                'paragraphs': [
                    {'frame': [f's_{i}' for i in range(6)]},
                    {'frame': [f's_{i}' for i in range(6, 12)]},
                ],
            }
            mv76_secs.append(sec3_obj)
            mv84_secs.append(sec3_obj)
            for s_idx in range(10):
                if s_idx == 9:
                    r_a, r_b = ROLES[0], ROLES[1]
                    ry = None
                else:
                    c = int((f * 2 + j + s_idx) % 9)
                    r_a = r_b = ROLES[c]
                    ry = c
                marks_obj: dict[str, dict[str, str]] = {}
                for m_idx, m in enumerate(MARKS):
                    # Rare marks have lower prevalence; passing marks ~30-45%
                    if s_idx == 8 and m_idx == 0:
                        marks_obj[m] = {'A': 'yes', 'B': 'no'}
                        my = None
                    else:
                        if m in ('boosted', 'scope_or_limitation'):
                            pos = ((f + j + s_idx + m_idx) % 7) == 0
                        else:
                            pos = ((f + j + s_idx + m_idx) % 3) == 0
                        lbl = 'yes' if pos else 'no'
                        marks_obj[m] = {'A': lbl, 'B': lbl}
                        my = 1 if pos else 0
                    mv76_mark_y[m].append(my)
                    mv84_mark_y[m].append(my)
                row = {
                    'doc': d,
                    'section': sec3,
                    'sentence': s_idx,
                    'fold': f,
                    'use': 'main',
                    'counts': True,
                    'role': {'A': r_a, 'B': r_b},
                    'marks': marks_obj,
                }
                mv76_tbl.append(row)
                mv84_tbl.append(row)
                mv76_role_y.append(ry)
                mv84_role_y.append(ry)
                mv76_eval_indices.append(cur76 + s_idx)
                mv84_eval_indices.append(cur84 + s_idx)
                src_slice = ('mv64', 'mv67', 'mv73')[(f + j + s_idx) % 3]
                slice_entries[f'{d}\t{sec3}\t{s_idx}'] = src_slice
            cur76 += 12
            cur84 += 12

            # 2) Extra 5x section (mv78 slice)
            sec5 = 'sec_5x_extra'
            mv84_secs.append({
                'doc': d,
                'section': sec5,
                'paragraphs': [
                    {'frame': [f'e_{i}' for i in range(4)]},
                    {'frame': [f'e_{i}' for i in range(4, 8)]},
                ],
            })
            for s_idx in range(6):
                c = int((f + j * 3 + s_idx) % 9)
                r_a = r_b = ROLES[c]
                ry = c
                marks_obj = {}
                for m_idx, m in enumerate(MARKS):
                    if m in ('boosted', 'scope_or_limitation'):
                        pos = ((f + j + s_idx + m_idx) % 6) == 0
                    else:
                        pos = ((f + j + s_idx + m_idx) % 3) == 0
                    lbl = 'yes' if pos else 'no'
                    marks_obj[m] = {'A': lbl, 'B': lbl}
                    mv84_mark_y[m].append(1 if pos else 0)
                mv84_tbl.append({
                    'doc': d,
                    'section': sec5,
                    'sentence': s_idx,
                    'fold': f,
                    'use': 'main',
                    'counts': True,
                    'role': {'A': r_a, 'B': r_b},
                    'marks': marks_obj,
                })
                mv84_role_y.append(ry)
                mv84_eval_indices.append(cur84 + s_idx)
                slice_entries[f'{d}\t{sec5}\t{s_idx}'] = 'mv78'
            cur84 += 8

    def _gen_role_probs(y_list: list[int | None], err_rate: float, scale: float) -> np.ndarray:
        n = len(y_list)
        arr = np.zeros((3, n, 9), dtype=np.float64)
        for i, y in enumerate(y_list):
            if y is None:
                logits = rng.normal(0.0, 0.35, size=(3, 9))
            else:
                if rng.random() < err_rate:
                    wrong = (y + 1) % 9
                    logits = rng.normal(0.0, 0.45, size=(3, 9))
                    logits[:, wrong] += 1.4 * scale
                    logits[:, y] += 0.3
                else:
                    logits = rng.normal(0.0, 0.30, size=(3, 9))
                    logits[:, y] += 4.5 * scale
            arr[:, i, :] = _make_softmax(logits)
        return arr

    def _gen_mark_probs(y_list: list[int | None], err_rate: float, scale: float) -> np.ndarray:
        n = len(y_list)
        arr = np.zeros((3, n, 2), dtype=np.float64)
        for i, y in enumerate(y_list):
            if y is None:
                z = rng.normal(0.0, 0.3, size=(3,))
            else:
                if rng.random() < err_rate:
                    sign = -1.0 if y == 1 else 1.0
                    z = sign * 1.1 * scale + rng.normal(0.0, 0.4, size=(3,))
                else:
                    sign = 1.0 if y == 1 else -1.0
                    z = sign * 4.0 * scale + rng.normal(0.0, 0.35, size=(3,))
            p_yes = _make_sigmoid(z)
            arr[:, i, 0] = 1.0 - p_yes
            arr[:, i, 1] = p_yes
        return arr

    # Build full context-length arrays for mv84 and mv76
    npz84: dict[str, np.ndarray] = {}
    npz76: dict[str, np.ndarray] = {}

    r84_full = np.full((3, cur84, 9), 1.0 / 9.0, dtype=np.float64)
    r84_full[:, mv84_eval_indices, :] = _gen_role_probs(mv84_role_y, err_rate=0.14, scale=1.2)
    npz84['shared__role'] = r84_full

    r76_full = np.full((3, cur76, 9), 1.0 / 9.0, dtype=np.float64)
    r76_full[:, mv76_eval_indices, :] = _gen_role_probs(mv76_role_y, err_rate=0.22, scale=1.0)
    npz76['shared__role'] = r76_full

    for m in MARKS:
        m84_full = np.full((3, cur84, 2), 0.5, dtype=np.float64)
        m84_full[:, mv84_eval_indices, :] = _gen_mark_probs(mv84_mark_y[m], err_rate=0.07, scale=1.25)
        npz84[f'shared__{m}'] = m84_full

        m76_full = np.full((3, cur76, 2), 0.5, dtype=np.float64)
        m76_full[:, mv76_eval_indices, :] = _gen_mark_probs(mv76_mark_y[m], err_rate=0.11, scale=1.05)
        npz76[f'shared__{m}'] = m76_full

    # Write mv75/table_compat.jsonl (identical to mv76/table_compat.jsonl)
    _write_jsonl(mv75_dir / 'table_compat.jsonl', mv76_tbl)

    # Write mv76
    _write_jsonl(mv76_dir / 'sections_compat.jsonl', mv76_secs)
    _write_jsonl(mv76_dir / 'table_compat.jsonl', mv76_tbl)
    np.savez(mv76_dir / 'predictions.npz', **npz76)
    _write_json(mv76_dir / 'freeze.json', {'ok': True, 'row': 'MV-76'})
    _write_json(mv76_dir / 'plan.json', {
        'folds': 5,
        'roles': ROLES,
        'marks': MARKS,
        'heads': {
            'role': {'classes': ROLES},
            **{m: {'classes': ['no', 'yes']} for m in MARKS},
        },
        'files': {
            'table': str(mv76_dir / 'table_compat.jsonl'),
            'sections': str(mv76_dir / 'sections_compat.jsonl'),
        },
        'files_sha256': {
            'table': _sha256(mv76_dir / 'table_compat.jsonl'),
            'sections': _sha256(mv76_dir / 'sections_compat.jsonl'),
        },
    })
    _write_json(mv76_dir / 'predictions.json', {
        'complete': True,
        'short': [],
        'nonfinite': [],
        'plan_sha256': _sha256(mv76_dir / 'plan.json'),
        'predictions_sha256': _sha256(mv76_dir / 'predictions.npz'),
    })
    _write_json(mv76_dir / 'results.json', {'ok': True})

    # Write mv84
    _write_jsonl(mv84_dir / 'sections_compat.jsonl', mv84_secs)
    _write_jsonl(mv84_dir / 'table_compat.jsonl', mv84_tbl)
    np.savez(mv84_dir / 'predictions.npz', **npz84)
    _write_json(mv84_dir / 'freeze.json', {'ok': True, 'row': 'MV-84'})
    _write_json(mv84_dir / 'config.json', {'ok': True, 'row': 'MV-84'})
    _write_json(mv84_dir / 'slice_map.json', {'entries': slice_entries})
    _write_json(mv84_dir / 'plan.json', {
        'folds': 5,
        'roles': ROLES,
        'marks': MARKS,
        'heads': {
            'role': {'classes': ROLES},
            **{m: {'classes': ['no', 'yes']} for m in MARKS},
        },
        'files': {
            'table': str(mv84_dir / 'table_compat.jsonl'),
            'sections': str(mv84_dir / 'sections_compat.jsonl'),
        },
        'files_sha256': {
            'table': _sha256(mv84_dir / 'table_compat.jsonl'),
            'sections': _sha256(mv84_dir / 'sections_compat.jsonl'),
        },
    })
    _write_json(mv84_dir / 'predictions.json', {
        'complete': True,
        'short': [],
        'nonfinite': [],
        'plan_sha256': _sha256(mv84_dir / 'plan.json'),
        'predictions_sha256': _sha256(mv84_dir / 'predictions.npz'),
    })
    _write_json(mv84_dir / 'results.json', {'ok': True})

    expected_sha = {
        'mv84': {rel: _sha256(mv84_dir / rel) for rel in op.MV84_SHA256},
        'mv76': {rel: _sha256(mv76_dir / rel) for rel in op.MV76_SHA256},
        'mv75': {rel: _sha256(mv75_dir / rel) for rel in op.MV75_SHA256},
    }
    return {
        'mv84_dir': mv84_dir,
        'mv76_dir': mv76_dir,
        'mv75_dir': mv75_dir,
        'mv33_dir': mv33_dir,
        'expected_sha': expected_sha,
        'n_mv84': len(mv84_tbl),
        'n_mv76': len(mv76_tbl),
    }


class TestD1125xG04OperationalDiscovery(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, seed=101)
            # Strip ALL label fields from table_compat.jsonl to prove Step 1 never touches labels
            for p in (
                fx['mv84_dir'] / 'table_compat.jsonl',
                fx['mv76_dir'] / 'table_compat.jsonl',
                fx['mv75_dir'] / 'table_compat.jsonl',
            ):
                stripped = []
                for line in p.read_text(encoding='utf-8').splitlines():
                    obj = json.loads(line)
                    obj.pop('role', None)
                    obj.pop('marks', None)
                    stripped.append(obj)
                _write_jsonl(p, stripped)

            # Re-sync plan.json table sha256 and predictions.json plan_sha256
            for run_dir in (fx['mv84_dir'], fx['mv76_dir']):
                plan = json.loads((run_dir / 'plan.json').read_text(encoding='utf-8'))
                plan['files_sha256']['table'] = _sha256(run_dir / 'table_compat.jsonl')
                _write_json(run_dir / 'plan.json', plan)
                pred = json.loads((run_dir / 'predictions.json').read_text(encoding='utf-8'))
                pred['plan_sha256'] = _sha256(run_dir / 'plan.json')
                _write_json(run_dir / 'predictions.json', pred)

            exp_sha = {
                'mv84': {rel: _sha256(fx['mv84_dir'] / rel) for rel in op.MV84_SHA256},
                'mv76': {rel: _sha256(fx['mv76_dir'] / rel) for rel in op.MV76_SHA256},
                'mv75': {rel: _sha256(fx['mv75_dir'] / rel) for rel in op.MV75_SHA256},
            }
            out_dir = root / 'mv90_out'
            rec_path = root / 'prereg.json'

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz_res = op.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    expected_sha256=exp_sha,
                )
                vf_res = op.verify_freeze(
                    out=out_dir,
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=exp_sha,
                )

            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ['freeze.json'])
            self.assertFalse(frz_res['step2_run'])
            self.assertFalse(frz_res['predictions_npz_loaded'])
            self.assertFalse(frz_res['labels_inspected'])
            self.assertEqual(frz_res['cloud_spend_usd'], 0.0)
            self.assertTrue(vf_res['ok'])
            # Zero doc/section IDs leaked into preregistration JSON
            rec_text = rec_path.read_text(encoding='utf-8')
            self.assertNotIn('doc_0_0', rec_text)
            self.assertNotIn('sec_3x_0', rec_text)

    def test_visibility_band_mapping_boundaries_and_heads(self) -> None:
        self.assertEqual(op.visibility_band(0.0), 'show_provisional')
        self.assertEqual(op.visibility_band(0.10), 'show_provisional')
        self.assertEqual(op.visibility_band(0.100001), 'cautious')
        self.assertEqual(op.visibility_band(0.30), 'cautious')
        self.assertEqual(op.visibility_band(0.300001), 'hide_provisional')
        self.assertEqual(op.visibility_band(1.0), 'hide_provisional')
        self.assertEqual(op.visibility_band(float('nan')), 'undefined')

        # Synthetic per-role precision/recall error check
        y_true = np.array([0, 0, 1, 1, 2, 2, 8, 8], dtype=np.int64)
        y_pred = np.array([0, 0, 1, 2, 2, 2, 8, 8], dtype=np.int64)
        per_role = op.per_role_visibility_metrics(y_pred, y_true, ROLES)
        # Role 0: 2/2 true, 2/2 pred -> recall_err=0.0, prec_err=0.0 -> show_provisional
        self.assertAlmostEqual(per_role[ROLES[0]]['recall_err'], 0.0, places=12)
        self.assertAlmostEqual(per_role[ROLES[0]]['precision_err'], 0.0, places=12)
        self.assertEqual(per_role[ROLES[0]]['recall_err_band'], 'show_provisional')
        # Role 1: 1/2 recall -> recall_err=0.5 -> hide_provisional; 1/1 prec -> prec_err=0.0
        self.assertAlmostEqual(per_role[ROLES[1]]['recall_err'], 0.5, places=12)
        self.assertAlmostEqual(per_role[ROLES[1]]['precision_err'], 0.0, places=12)
        self.assertEqual(per_role[ROLES[1]]['recall_err_band'], 'hide_provisional')
        # Role 2: 2/2 recall -> recall_err=0.0; 2/3 prec -> prec_err=1/3 -> hide_provisional
        self.assertAlmostEqual(per_role[ROLES[2]]['precision_err'], 1.0 / 3.0, places=12)
        self.assertEqual(per_role[ROLES[2]]['precision_err_band'], 'hide_provisional')
        # Outside ('other', index 8): 2/2
        self.assertEqual(per_role['other']['n_true'], 2)
        self.assertEqual(per_role['other']['recall_err_band'], 'show_provisional')

        # Binary mark metrics at 0.50 and nested-CV t_oof
        rng = np.random.default_rng(7)
        y_bin = np.array([0, 1] * 25, dtype=np.int8)
        folds = np.array([i % 5 for i in range(50)], dtype=np.int64)
        p_yes = np.where(y_bin == 1, rng.uniform(0.35, 0.85, size=50), rng.uniform(0.05, 0.30, size=50))
        m_res = op.evaluate_binary_mark_visibility(p_yes, y_bin, folds)
        self.assertIn('at_050', m_res)
        self.assertIn('at_t_oof', m_res)
        self.assertEqual(len(m_res['at_t_oof']['fold_thresholds']), 5)
        for mode in ('at_050', 'at_t_oof'):
            self.assertIn(m_res[mode]['visibility_band'], ('show_provisional', 'cautious', 'hide_provisional'))
            self.assertGreaterEqual(m_res[mode]['overall_err'], 0.0)
            self.assertLessEqual(m_res[mode]['overall_err'], 1.0)
            self.assertGreaterEqual(m_res[mode]['balanced_err'], 0.0)
            self.assertLessEqual(m_res[mode]['balanced_err'], 1.0)

    def test_oof_temperature_scaling_multiclass_and_binary_zero_leakage(self) -> None:
        rng = np.random.default_rng(123)
        n = 250
        folds = np.array([i % 5 for i in range(n)], dtype=np.int64)

        # 1) Multiclass role overconfident probabilities -> T > 1 lowers NLL
        y_role = rng.integers(0, 9, size=n)
        logits_r = rng.normal(0.0, 1.0, size=(n, 9))
        logits_r[np.arange(n), y_role] += 2.2
        p_over_r = _make_softmax(logits_r * 2.5)
        fit_r = op.fit_temperature_oof(p_over_r, y_role, folds)
        for t_k, g_k in zip(fit_r['fold_temperatures'], fit_r['fold_grad_norms']):
            self.assertGreater(t_k, 1.1)
            self.assertLessEqual(g_k, 1e-12)
        raw_r = op.calibration_metrics(p_over_r, y_role)
        scl_r = op.calibration_metrics(fit_r['p_oof_scaled'], y_role)
        self.assertLess(scl_r['nll'], raw_r['nll'])

        # Zero-leakage proof: mutating fold 0 labels must NOT change fold 0 temperature T_0
        y_role_mut = y_role.copy()
        y_role_mut[folds == 0] = (y_role_mut[folds == 0] + 1) % 9
        fit_r_mut = op.fit_temperature_oof(p_over_r, y_role_mut, folds)
        self.assertAlmostEqual(fit_r['fold_temperatures'][0], fit_r_mut['fold_temperatures'][0], places=14)

        # 2) Binary mark overconfident probabilities + extreme 0.0/1.0 clamping
        y_bin = rng.integers(0, 2, size=n).astype(np.int8)
        z_b = np.where(y_bin == 1, 1.8, -1.8) + rng.normal(0.0, 1.2, size=n)
        p_yes = _make_sigmoid(z_b * 2.5)
        p_yes[0] = 0.0
        p_yes[1] = 1.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit_b = op.fit_binary_temperature_oof(p_yes, y_bin, folds)
            raw_b = op.binary_calibration_metrics(p_yes, y_bin)
            scl_b = op.binary_calibration_metrics(fit_b['p_oof_scaled'], y_bin)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])
        for t_k, g_k in zip(fit_b['fold_temperatures'], fit_b['fold_grad_norms']):
            self.assertGreater(t_k, 1.1)
            self.assertLessEqual(g_k, 1e-12)
        self.assertLess(scl_b['nll'], raw_b['nll'])

        # Zero-leakage proof for binary temperature scaling
        y_bin_mut = y_bin.copy()
        y_bin_mut[folds == 2] = 1 - y_bin_mut[folds == 2]
        fit_b_mut = op.fit_binary_temperature_oof(p_yes, y_bin_mut, folds)
        self.assertAlmostEqual(fit_b['fold_temperatures'][2], fit_b_mut['fold_temperatures'][2], places=14)

    def test_error_detection_aurc_ties_and_g04_policy(self) -> None:
        # Exact tie-aware AURC vs brute-force permutation expectation on N=6 with ties
        scores = np.array([0.9, 0.9, 0.7, 0.7, 0.7, 0.2], dtype=np.float64)
        errors = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
        res = op.aurc_and_eaurc(scores, errors)
        # Enumerate all permutations within tied blocks: {0,1}, {2,3,4}, {5}
        perms = []
        for p1 in itertools.permutations([0, 1]):
            for p2 in itertools.permutations([2, 3, 4]):
                order = list(p1) + list(p2) + [5]
                e_ord = errors[order]
                cum_risk = np.cumsum(e_ord) / np.arange(1, 7, dtype=np.float64)
                perms.append(float(np.mean(cum_risk)))
        self.assertAlmostEqual(res['aurc'], float(np.mean(perms)), places=12)
        self.assertGreaterEqual(res['e_aurc'], -1e-14)

        # Error detection AUROC / PR-AUC sanity
        ed = op.error_detection_metrics(
            np.array([0.95, 0.90, 0.85, 0.30, 0.25, 0.20]),
            np.array([0, 0, 0, 1, 1, 1], dtype=np.int8),
        )
        self.assertAlmostEqual(ed['error_auroc'], 1.0, places=12)
        self.assertAlmostEqual(ed['error_pr_auc'], 1.0, places=12)

        # OOF g04_10pct_policy: high-confidence half has 0% error, low-confidence half has 50% error
        s_tr = np.array([0.95, 0.90, 0.85, 0.80, 0.40, 0.35, 0.30, 0.25])
        e_tr = np.array([0, 0, 0, 0, 1, 0, 1, 0], dtype=np.int8)
        tau = op._fit_g04_10pct_tau(s_tr, e_tr, target_err=0.10)
        self.assertAlmostEqual(tau, 0.80, places=12)
        # All errors -> +inf
        self.assertTrue(math.isinf(op._fit_g04_10pct_tau(s_tr, np.ones_like(e_tr), target_err=0.10)))

    def test_end_to_end_run_paired_5x_vs_3x_and_k1_vs_k3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, seed=2026)
            out_dir = root / 'mv90_out'
            rec_path = root / 'prereg.json'

            op.freeze(
                mv84_dir=fx['mv84_dir'],
                mv76_dir=fx['mv76_dir'],
                mv75_dir=fx['mv75_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out_dir,
                record_path=rec_path,
                expected_sha256=fx['expected_sha'],
            )
            res = op.run(
                out=out_dir,
                mv84_dir=fx['mv84_dir'],
                mv76_dir=fx['mv76_dir'],
                mv75_dir=fx['mv75_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=rec_path,
                expected_sha256=fx['expected_sha'],
                bootstrap_draws=40,
            )

            # Strict RFC 8259 JSON (no NaN/Infinity)
            raw_text = (out_dir / 'results.json').read_text(encoding='utf-8')
            parsed = json.loads(raw_text)
            json.dumps(parsed, allow_nan=False)

            # Block 1: role + all 9 marks
            b1 = res['block1_visibility_audit']
            self.assertEqual(len(b1['role']['per_role']), 9)
            self.assertEqual(set(b1['marks'].keys()), set(MARKS))
            for m in MARKS:
                self.assertIn('at_050', b1['marks'][m])
                self.assertIn('at_t_oof', b1['marks'][m])

            # Block 2: full 5x 10-head calibration/triage + paired 5x vs 3x on aligned subset
            b2 = res['block2_calibration_and_triage']
            self.assertIn('role', b2['full_5x'])
            self.assertEqual(set(b2['full_5x']['marks'].keys()), set(MARKS))
            self.assertEqual(
                set(b2['full_5x']['role']['selective_triage']['coverage_curve'].keys()),
                {'0.50', '0.60', '0.70', '0.80', '0.90', '1.00'},
            )
            paired = b2['paired_5x_minus_3x_mv75_subset']
            self.assertEqual(paired['aligned_sentences'], fx['n_mv76'])
            for k in (
                'error_auroc', 'ece_scaled', 'nll_scaled', 'aurc',
                'g04_10pct_coverage', 'g04_10pct_err', 'kappa@0.70', 'err@0.70',
            ):
                self.assertIn(k, paired['role']['delta'])
            self.assertEqual(set(paired['marks'].keys()), set(MARKS))
            for m in MARKS:
                for mk in ('ece_scaled', 'nll_scaled', 'err_050', 'kappa_050'):
                    self.assertIn(mk, paired['marks'][m]['delta'])

            # Block 3: K=1 vs K=3 live-editor trade-off
            b3 = res['block3_k1_vs_k3']
            for key in ('seed_0_minus_k3', 'k1_mean_minus_k3'):
                self.assertIn(key, b3['paired'])
                for rk in ('kappa', 'error_auroc', 'nll_scaled', 'aurc', 'g04_10pct_coverage', 'kappa@0.70'):
                    self.assertIn(rk, b3['paired'][key]['role'])
                self.assertEqual(set(b3['paired'][key]['marks'].keys()), set(MARKS))

            # All 4 verdicts present
            self.assertEqual(
                set(res['verdicts'].keys()),
                {
                    'scaling_triage_verdict',
                    'visibility_band_verdict',
                    'mark_calibration_verdict',
                    'single_seed_viability_verdict',
                },
            )

    def test_evaluate_verdicts_all_branches(self) -> None:
        base_marks_improve = {m: (-0.05, -0.01) for m in PASSING_MARKS}
        base_marks_err_ok = {m: 0.08 for m in PASSING_MARKS}
        base_marks_k1_ok = {m: -0.01 for m in PASSING_MARKS}

        # 1) All positive/best branches
        v1 = op.evaluate_verdicts(
            delta_g04_10pct_coverage_ci_lo=0.02,
            delta_g04_10pct_coverage_ci_hi=0.08,
            delta_aurc_ci_lo=-0.03,
            delta_aurc_ci_hi=-0.01,
            role_err=0.22,
            passing_mark_errs=base_marks_err_ok,
            passing_mark_delta_nll_cis=base_marks_improve,
            k1_delta_role_kappa_ci_lo=-0.015,
            k1_delta_role_kappa_ci_hi=0.005,
            k1_delta_g04_10pct_cov_ci_lo=-0.04,
            k1_delta_g04_10pct_cov_ci_hi=0.01,
            k1_passing_mark_delta_kappa_ci_lo=base_marks_k1_ok,
        )
        self.assertEqual(v1['scaling_triage_verdict'], '5x_improves_triage_over_3x')
        self.assertEqual(v1['visibility_band_verdict'], 'all_passing_heads_within_g04_bounds')
        self.assertEqual(v1['mark_calibration_verdict'], 'temp_scaling_improves_passing_marks')
        self.assertEqual(v1['single_seed_viability_verdict'], 'single_seed_viable_for_live_budget')

        # 2) Hurts / fails branches
        marks_hurt = dict(base_marks_improve)
        marks_hurt['hedged'] = (0.001, 0.02)
        marks_err_hide = dict(base_marks_err_ok)
        marks_err_hide['evaluative'] = 0.31
        v2 = op.evaluate_verdicts(
            delta_g04_10pct_coverage_ci_lo=-0.06,
            delta_g04_10pct_coverage_ci_hi=-0.01,
            delta_aurc_ci_lo=-0.01,
            delta_aurc_ci_hi=0.01,
            role_err=0.22,
            passing_mark_errs=marks_err_hide,
            passing_mark_delta_nll_cis=marks_hurt,
            k1_delta_role_kappa_ci_lo=-0.05,
            k1_delta_role_kappa_ci_hi=-0.025,
            k1_delta_g04_10pct_cov_ci_lo=-0.04,
            k1_delta_g04_10pct_cov_ci_hi=0.01,
            k1_passing_mark_delta_kappa_ci_lo=base_marks_k1_ok,
        )
        self.assertEqual(v2['scaling_triage_verdict'], '5x_hurts_triage_vs_3x')
        self.assertEqual(v2['visibility_band_verdict'], 'head_exceeds_g04_hide_bar')
        self.assertEqual(v2['mark_calibration_verdict'], 'temp_scaling_hurts_passing_marks')
        self.assertEqual(v2['single_seed_viability_verdict'], 'ensemble_required_for_quality')

        # 3) Middle / mixed / uncertain branches
        marks_err_cautious = dict(base_marks_err_ok)
        marks_err_cautious['hedged'] = 0.15
        marks_4_improve = {
            m: ((-0.04, -0.01) if i < 4 else (-0.02, 0.01))
            for i, m in enumerate(PASSING_MARKS)
        }
        v3 = op.evaluate_verdicts(
            delta_g04_10pct_coverage_ci_lo=-0.01,
            delta_g04_10pct_coverage_ci_hi=0.04,
            delta_aurc_ci_lo=-0.02,
            delta_aurc_ci_hi=0.005,
            role_err=0.25,
            passing_mark_errs=marks_err_cautious,
            passing_mark_delta_nll_cis=marks_4_improve,
            k1_delta_role_kappa_ci_lo=-0.03,
            k1_delta_role_kappa_ci_hi=-0.005,
            k1_delta_g04_10pct_cov_ci_lo=-0.06,
            k1_delta_g04_10pct_cov_ci_hi=-0.01,
            k1_passing_mark_delta_kappa_ci_lo=base_marks_k1_ok,
        )
        self.assertEqual(v3['scaling_triage_verdict'], '5x_triage_comparable_or_mixed')
        self.assertEqual(v3['visibility_band_verdict'], 'some_passing_heads_need_triage')
        self.assertEqual(v3['mark_calibration_verdict'], 'temp_scaling_neutral_or_mixed_on_marks')
        self.assertEqual(v3['single_seed_viability_verdict'], 'single_seed_tradeoff_uncertain')

        # 4) Alternate hurt triggers (AURC ci_lo > 0, cov ci_hi < -0.05, role_err > 0.30, 5 marks improve)
        marks_5_improve = {
            m: ((-0.04, -0.01) if i < 5 else (-0.02, 0.01))
            for i, m in enumerate(PASSING_MARKS)
        }
        v4 = op.evaluate_verdicts(
            delta_g04_10pct_coverage_ci_lo=-0.01,
            delta_g04_10pct_coverage_ci_hi=0.03,
            delta_aurc_ci_lo=0.002,
            delta_aurc_ci_hi=0.02,
            role_err=0.31,
            passing_mark_errs=base_marks_err_ok,
            passing_mark_delta_nll_cis=marks_5_improve,
            k1_delta_role_kappa_ci_lo=-0.01,
            k1_delta_role_kappa_ci_hi=0.01,
            k1_delta_g04_10pct_cov_ci_lo=-0.09,
            k1_delta_g04_10pct_cov_ci_hi=-0.06,
            k1_passing_mark_delta_kappa_ci_lo=base_marks_k1_ok,
        )
        self.assertEqual(v4['scaling_triage_verdict'], '5x_hurts_triage_vs_3x')
        self.assertEqual(v4['visibility_band_verdict'], 'head_exceeds_g04_hide_bar')
        self.assertEqual(v4['mark_calibration_verdict'], 'temp_scaling_improves_passing_marks')
        self.assertEqual(v4['single_seed_viability_verdict'], 'ensemble_required_for_quality')

    def test_fail_closed_verify_freeze_and_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, seed=303)
            out_dir = root / 'mv90_out'
            rec_path = root / 'prereg.json'

            op.freeze(
                mv84_dir=fx['mv84_dir'],
                mv76_dir=fx['mv76_dir'],
                mv75_dir=fx['mv75_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out_dir,
                record_path=rec_path,
                expected_sha256=fx['expected_sha'],
            )

            # 1) Extra file in Step 1 out_dir refused
            stray = out_dir / 'stray.txt'
            stray.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                op.verify_freeze(
                    out=out_dir,
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
            stray.unlink()

            # 2) Mutated preregistration hash refused
            orig_rec = rec_path.read_text(encoding='utf-8')
            rec_obj = json.loads(orig_rec)
            rec_obj['freeze_sha256'] = '0' * 64
            _write_json(rec_path, rec_obj)
            with self.assertRaises(SystemExit):
                op.verify_freeze(
                    out=out_dir,
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
            with self.assertRaises(SystemExit):
                op.run(
                    out=out_dir,
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                    bootstrap_draws=10,
                )
            rec_path.write_text(orig_rec, encoding='utf-8')

            # 3) Mutated code hash refused
            with mock.patch.object(op, '_code_hashes', return_value={'tampered': 'f' * 64}):
                with self.assertRaises(SystemExit):
                    op.verify_freeze(
                        out=out_dir,
                        mv84_dir=fx['mv84_dir'],
                        mv76_dir=fx['mv76_dir'],
                        mv75_dir=fx['mv75_dir'],
                        mv33_dir=fx['mv33_dir'],
                        record_path=rec_path,
                        expected_sha256=fx['expected_sha'],
                    )

            # 4) Mutated upstream file hash refused
            cfg_path = fx['mv84_dir'] / 'config.json'
            orig_cfg = cfg_path.read_bytes()
            cfg_path.write_bytes(orig_cfg + b' ')
            with self.assertRaises(SystemExit):
                op.verify_freeze(
                    out=out_dir,
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
            with self.assertRaises(SystemExit):
                op.run(
                    out=out_dir,
                    mv84_dir=fx['mv84_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                    bootstrap_draws=10,
                )
            cfg_path.write_bytes(orig_cfg)


if __name__ == '__main__':
    unittest.main()
