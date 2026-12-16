"""Unit tests for MV-89 (D-112 v3 G-04.4/LY-03 confidence calibration & selective-triage discovery)."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_confidence_triage_discovery as ct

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


def _build_synthetic_fixture(root: Path, *, seed: int = 42, mv76_use_slice: bool = True) -> dict:
    """Build a complete self-consistent synthetic mv75/mv76/mv78/mv82/mv33 tree."""
    rng = np.random.default_rng(seed)
    mv75_dir = root / 'mv75'
    mv76_dir = root / 'mv76'
    mv78_dir = root / 'mv78'
    mv82_dir = root / 'mv82'
    mv33_dir = root / 'mv33'
    for d_path in (mv75_dir, mv76_dir, mv78_dir, mv82_dir, mv33_dir):
        d_path.mkdir(parents=True, exist_ok=True)
    _write_jsonl(mv33_dir / 'sections.jsonl', [{'doc': 'mv33_holdout_doc_0', 'section': 's0'}])

    # 10 docs across 5 folds (2 docs per fold); first 5 docs also appear in mv82 with disjoint sections
    docs_by_fold = {f: [f'doc_{f}_{j}' for j in range(2)] for f in range(5)}
    all_docs = [d for f in range(5) for d in docs_by_fold[f]]
    ext_docs = [docs_by_fold[f][0] for f in range(5)]

    # Build mv75 sections (1 section per doc, 2 paragraphs of 6 sents = 12 context sents; 10 eval sents)
    mv75_secs: list[dict] = []
    mv75_tbl: list[dict] = []
    mv75_y_true: list[int | None] = []
    mv75_eval_indices: list[int] = []
    cursor = 0
    for f in range(5):
        for d in docs_by_fold[f]:
            sec = 'sec_cv_0'
            mv75_secs.append({
                'doc': d,
                'section': sec,
                'paragraphs': [
                    {'frame': [f's_{i}' for i in range(6)]},
                    {'frame': [f's_{i}' for i in range(6, 12)]},
                ],
            })
            for s_idx in range(10):
                # 10% LLM disagreement
                if s_idx == 9:
                    r_a, r_b = ROLES[0], ROLES[1]
                    y_val = None
                else:
                    c = int((f + s_idx) % 9)
                    r_a = r_b = ROLES[c]
                    y_val = c
                mv75_tbl.append({
                    'doc': d,
                    'section': sec,
                    'sentence': s_idx,
                    'fold': f,
                    'use': 'main',
                    'counts': True,
                    'role': {'A': r_a, 'B': r_b},
                    'marks': {m: {'A': 'no', 'B': 'no'} for m in MARKS},
                })
                mv75_y_true.append(y_val)
                mv75_eval_indices.append(cursor + s_idx)
            cursor += 12
    mv75_total_ctx = cursor

    # Build mv82 sections (disjoint section id 'sec_ext_0', 12 eval sents per doc)
    mv82_secs: list[dict] = []
    mv82_tbl: list[dict] = []
    mv82_y_true: list[int | None] = []
    mv78_folds_decl = {str(f): {'documents': 0, 'sentences': 0} for f in range(5)}
    for f, d in enumerate(ext_docs):
        sec = 'sec_ext_0'
        mv82_secs.append({
            'doc': d,
            'section': sec,
            'paragraphs': [
                {'frame': [f'e_{i}' for i in range(6)]},
                {'frame': [f'e_{i}' for i in range(6, 12)]},
            ],
        })
        mv78_folds_decl[str(f)]['documents'] += 1
        for s_idx in range(12):
            if s_idx == 11:
                r_a, r_b = ROLES[2], ROLES[3]
                agreed_r = None
                y_val = None
            else:
                c = int((f * 2 + s_idx) % 9)
                r_a = r_b = ROLES[c]
                agreed_r = ROLES[c]
                y_val = c
            mv82_tbl.append({
                'doc': d,
                'section': sec,
                'sentence': s_idx,
                'mv75_fold': f,
                'agreed_role': agreed_r,
                'role': {'A': r_a, 'B': r_b},
                'marks': {m: {'A': 'no', 'B': 'no'} for m in MARKS},
            })
            mv82_y_true.append(y_val)
            mv78_folds_decl[str(f)]['sentences'] += 1

    # Generate informative synthetic (3, N, 9) probabilities:
    # - correct rows have high logit margin (overconfident so T > 1 lowers NLL)
    # - error rows have lower confidence
    # - LLM-disagreement rows have low confidence
    def _gen_probs(y_list: list[int | None], err_rate: float, scale: float) -> np.ndarray:
        n = len(y_list)
        arr = np.zeros((3, n, 9), dtype=np.float64)
        for i, y in enumerate(y_list):
            if y is None:
                base_logits = rng.normal(0.0, 0.35, size=(3, 9))
            else:
                is_err = rng.random() < err_rate
                if is_err:
                    wrong = (y + 1) % 9
                    base_logits = rng.normal(0.0, 0.4, size=(3, 9))
                    base_logits[:, wrong] += 1.2 * scale
                    base_logits[:, y] += 0.3
                else:
                    base_logits = rng.normal(0.0, 0.25, size=(3, 9))
                    base_logits[:, y] += 4.5 * scale
            arr[:, i, :] = _make_softmax(base_logits)
        return arr

    p75_eval = _gen_probs(mv75_y_true, err_rate=0.25, scale=1.0)
    p76_eval = _gen_probs(mv75_y_true, err_rate=0.18, scale=1.15)
    p82_75 = _gen_probs(mv82_y_true, err_rate=0.26, scale=1.0)
    p82_76 = _gen_probs(mv82_y_true, err_rate=0.17, scale=1.15)

    if mv76_use_slice:
        p75_full = np.full((3, mv75_total_ctx, 9), 1.0 / 9.0, dtype=np.float64)
        p75_full[:, mv75_eval_indices, :] = p75_eval
        p76_full = np.full((3, mv75_total_ctx, 9), 1.0 / 9.0, dtype=np.float64)
        p76_full[:, mv75_eval_indices, :] = p76_eval
    else:
        p75_full = p75_eval
        p76_full = p76_eval

    # Write mv75
    _write_jsonl(mv75_dir / 'sections_compat.jsonl', mv75_secs)
    _write_jsonl(mv75_dir / 'table_compat.jsonl', mv75_tbl)
    np.savez(mv75_dir / 'predictions.npz', shared__role=p75_full)
    _write_json(mv75_dir / 'plan.json', {
        'folds': 5,
        'roles': ROLES,
        'marks': MARKS,
        'active_heads': ['role', *MARKS],
        'files_sha256': {
            'table': _sha256(mv75_dir / 'table_compat.jsonl'),
            'sections': _sha256(mv75_dir / 'sections_compat.jsonl'),
        },
    })
    _write_json(mv75_dir / 'predictions.json', {
        'complete': True,
        'short': [],
        'nonfinite': [],
        'plan_sha256': _sha256(mv75_dir / 'plan.json'),
        'predictions_sha256': _sha256(mv75_dir / 'predictions.npz'),
    })
    _write_json(mv75_dir / 'results.json', {'ok': True})

    # Write mv76
    np.savez(mv76_dir / 'predictions.npz', shared__role=p76_full)
    _write_json(mv76_dir / 'plan.json', {
        'folds': 5,
        'roles': ROLES,
        'marks': MARKS,
        'active_heads': ['role', *MARKS],
        'files_sha256': {
            'table': _sha256(mv75_dir / 'table_compat.jsonl'),
            'sections': _sha256(mv75_dir / 'sections_compat.jsonl'),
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

    # Write mv78
    _write_json(mv78_dir / 'freeze.json', {
        'slice': {
            'exclusions': {
                'mv33_docs_overlap': 0,
                'test_half_docs_overlap': 0,
                'sentence_keys_overlap': 0,
            },
        },
        'mv75_folds': mv78_folds_decl,
    })
    _write_jsonl(mv78_dir / 'run' / 'table.jsonl', [])
    _write_json(mv78_dir / 'run' / 'report.json', {'ok': True})

    # Write mv82
    _write_jsonl(mv82_dir / 'sections_compat.jsonl', mv82_secs)
    _write_jsonl(mv82_dir / 'table_compat.jsonl', mv82_tbl)
    _write_json(mv82_dir / 'freeze.json', {'ok': True})
    np.savez(mv82_dir / 'mv75_predictions.npz', shared__role=p82_75)
    np.savez(mv82_dir / 'mv76_predictions.npz', shared__role=p82_76)
    _write_json(mv82_dir / 'score_meta.json', {
        'complete': True,
        'freeze_sha256': _sha256(mv82_dir / 'freeze.json'),
        'mv75_predictions_sha256': _sha256(mv82_dir / 'mv75_predictions.npz'),
        'mv76_predictions_sha256': _sha256(mv82_dir / 'mv76_predictions.npz'),
        'n_eval_sentences': len(mv82_tbl),
    })
    _write_json(mv82_dir / 'eval_results.json', {'ok': True})

    expected_sha = {
        'mv75': {rel: _sha256(mv75_dir / rel) for rel in ct.MV75_SHA256},
        'mv76': {rel: _sha256(mv76_dir / rel) for rel in ct.MV76_SHA256},
        'mv78': {rel: _sha256(mv78_dir / rel) for rel in ct.MV78_SHA256},
        'mv82': {rel: _sha256(mv82_dir / rel) for rel in ct.MV82_SHA256},
    }
    return {
        'mv75_dir': mv75_dir,
        'mv76_dir': mv76_dir,
        'mv78_dir': mv78_dir,
        'mv82_dir': mv82_dir,
        'mv33_dir': mv33_dir,
        'expected_sha': expected_sha,
        'n_cv': len(mv75_tbl),
        'n_ext': len(mv82_tbl),
    }


class TestConfidenceTriageDiscovery(unittest.TestCase):
    def test_confidence_scorers_exact_properties(self) -> None:
        # Case 1: identical one-hot seeds (tests 0 * log 0 = 0 and max confidence)
        p_onehot = np.zeros((3, 1, 9), dtype=np.float64)
        p_onehot[:, 0, 2] = 1.0
        sc1 = ct.compute_confidence_scores(p_onehot)
        self.assertAlmostEqual(float(sc1['max_prob'][0]), 1.0, places=12)
        self.assertAlmostEqual(float(sc1['margin'][0]), 1.0, places=12)
        self.assertAlmostEqual(float(sc1['neg_entropy'][0]), 1.0, places=12)
        self.assertAlmostEqual(float(sc1['neg_seed_js'][0]), 1.0, places=12)

        # Case 2: identical uniform seeds
        p_unif = np.full((3, 1, 9), 1.0 / 9.0, dtype=np.float64)
        sc2 = ct.compute_confidence_scores(p_unif)
        self.assertAlmostEqual(float(sc2['max_prob'][0]), 1.0 / 9.0, places=12)
        self.assertAlmostEqual(float(sc2['margin'][0]), 0.0, places=12)
        self.assertAlmostEqual(float(sc2['neg_entropy'][0]), 0.0, places=12)
        self.assertAlmostEqual(float(sc2['neg_seed_js'][0]), 1.0, places=12)

        # Case 3: maximally disagreeing one-hot seeds across 3 distinct classes
        p_dis = np.zeros((3, 1, 9), dtype=np.float64)
        p_dis[0, 0, 0] = 1.0
        p_dis[1, 0, 1] = 1.0
        p_dis[2, 0, 2] = 1.0
        sc3 = ct.compute_confidence_scores(p_dis)
        self.assertAlmostEqual(float(sc3['max_prob'][0]), 1.0 / 3.0, places=12)
        self.assertAlmostEqual(float(sc3['margin'][0]), 0.0, places=12)
        expected_js = math.log(3.0) / math.log(9.0)
        self.assertAlmostEqual(float(sc3['neg_seed_js'][0]), 1.0 - expected_js, places=12)
        self.assertLess(float(sc3['neg_seed_js'][0]), 1.0)

        # Case 4: random valid simplex arrays stay strictly in [0, 1]
        rng = np.random.default_rng(123)
        p_rand = _make_softmax(rng.normal(0.0, 2.0, size=(3, 50, 9)))
        sc4 = ct.compute_confidence_scores(p_rand)
        for name in ct.SCORERS:
            vals = sc4[name]
            self.assertEqual(vals.shape, (50,))
            self.assertTrue(np.all(np.isfinite(vals)))
            self.assertTrue(np.all((vals >= 0.0) & (vals <= 1.0)))

    def test_fit_temperature_oof_optimality_bounds_and_order_preservation(self) -> None:
        rng = np.random.default_rng(7)
        n = 300
        y_true = rng.integers(0, 9, size=n)
        # Construct strongly overconfident logits (true T > 1)
        logits = rng.normal(0.0, 0.5, size=(n, 9))
        for i in range(n):
            if i % 4 == 0:
                logits[i, (y_true[i] + 1) % 9] += 5.0
            else:
                logits[i, y_true[i]] += 5.0
        p_bar = _make_softmax(logits)
        folds = np.arange(n) % 5

        res = ct.fit_temperature_oof(p_bar, y_true, folds, n_folds=5)
        self.assertEqual(len(res['fold_temperatures']), 5)
        self.assertEqual(len(res['fold_grad_norms']), 5)
        for t_k, g_k in zip(res['fold_temperatures'], res['fold_grad_norms']):
            self.assertGreater(t_k, 1.0)
            self.assertLessEqual(g_k, 1e-11)

        raw_cal = ct.calibration_metrics(p_bar, y_true)
        scaled_cal = ct.calibration_metrics(res['p_oof_scaled'], y_true)
        self.assertLess(scaled_cal['nll'], raw_cal['nll'])

        # Preserves argmax identically
        self.assertTrue(np.array_equal(np.argmax(res['p_oof_scaled'], axis=1), np.argmax(p_bar, axis=1)))

        # Symmetric-tail probabilities preserve max_prob rank order identically under any T > 0
        p_sym = np.full((20, 9), 0.0, dtype=np.float64)
        top_vals = np.linspace(0.20, 0.95, 20)
        for i, v in enumerate(top_vals):
            p_sym[i, :] = (1.0 - v) / 8.0
            p_sym[i, 0] = v
        p_sym_scaled = ct.apply_temperature(p_sym, 2.5)
        self.assertTrue(
            np.array_equal(np.argsort(np.max(p_sym, axis=1)), np.argsort(np.max(p_sym_scaled, axis=1)))
        )

        # Boundary clamping: 100% accurate confident predictions push u -> -3.0 (T = exp(-3))
        p_perf = np.full((50, 9), 0.05 / 8.0, dtype=np.float64)
        p_perf[:, 0] = 0.95
        y_perf = np.zeros(50, dtype=np.int64)
        t_lo, g_lo = ct.fit_scalar_temperature(np.log(np.clip(p_perf, 1e-12, 1.0)), y_perf)
        self.assertAlmostEqual(t_lo, math.exp(-3.0), places=10)
        self.assertGreaterEqual(g_lo, 0.0)

        # Boundary clamping: 100% wrong confident predictions push u -> +3.0 (T = exp(+3))
        y_wrong = np.ones(50, dtype=np.int64)
        t_hi, g_hi = ct.fit_scalar_temperature(np.log(np.clip(p_perf, 1e-12, 1.0)), y_wrong)
        self.assertAlmostEqual(t_hi, math.exp(3.0), places=10)
        self.assertLessEqual(g_hi, 0.0)

    def test_calibration_metrics_and_aurc_exact_properties(self) -> None:
        # Perfect calibration / zero error
        p = np.zeros((4, 9), dtype=np.float64)
        p[:, 0] = 1.0
        y = np.zeros(4, dtype=np.int64)
        cal = ct.calibration_metrics(p, y)
        self.assertAlmostEqual(cal['ece'], 0.0, places=12)
        self.assertAlmostEqual(cal['brier'], 0.0, places=12)
        self.assertAlmostEqual(cal['nll'], 0.0, places=10)

        # AURC & E-AURC: perfect ranking -> E-AURC == 0.0
        scores_perf = np.array([0.95, 0.85, 0.75, 0.40, 0.20], dtype=np.float64)
        errors = np.array([0, 0, 0, 1, 1], dtype=np.int8)
        r_perf = ct.aurc_and_eaurc(scores_perf, errors)
        self.assertAlmostEqual(r_perf['aurc'], r_perf['aurc_oracle'], places=12)
        self.assertAlmostEqual(r_perf['e_aurc'], 0.0, places=12)

        # Misranked confidences -> AURC > AURC_oracle and E-AURC > 0
        scores_bad = np.array([0.20, 0.40, 0.75, 0.95, 0.85], dtype=np.float64)
        r_bad = ct.aurc_and_eaurc(scores_bad, errors)
        self.assertGreater(r_bad['aurc'], r_bad['aurc_oracle'])
        self.assertGreater(r_bad['e_aurc'], 0.0)

        # Exact tie handling: all tied scores -> risk is constant error rate at every k
        scores_tied = np.full(5, 0.5, dtype=np.float64)
        r_tied = ct.aurc_and_eaurc(scores_tied, errors)
        self.assertAlmostEqual(r_tied['aurc'], 0.4, places=12)
        self.assertAlmostEqual(r_tied['e_aurc'], 0.4 - r_tied['aurc_oracle'], places=12)

    def test_evaluate_verdicts_exhaustive_reachability(self) -> None:
        # 1. error_detection_verdict: all 3 outcomes
        v1 = ct.evaluate_verdicts(
            mv76_cv_error_auroc_ci_lo=0.78,
            mv76_ext_error_auroc=0.80,
            mv76_cv_delta_nll_ci_lo=-0.12,
            mv76_cv_delta_nll_ci_hi=-0.04,
            mv76_ext_delta_nll=-0.05,
            mv76_cv_delta_kappa_70_ci_lo=0.05,
            mv76_cv_delta_kappa_70_ci_hi=0.12,
            mv76_ext_delta_kappa_70=0.06,
            mv76_ext_err_70=0.10,
            mv76_ext_err_all=0.22,
            mv76_alt_scorer_deltas={'margin': (0.02, 0.03), 'neg_entropy': (-0.01, 0.0), 'neg_seed_js': (-0.02, -0.01)},
        )
        self.assertEqual(v1['error_detection_verdict'], 'confidence_flags_disagreements_strongly')
        self.assertEqual(v1['temp_scaling_verdict'], 'temp_scaling_improves_calibration')
        self.assertEqual(v1['selective_triage_verdict'], 'triage_lifts_accepted_quality_externally')
        self.assertEqual(v1['scorer_comparison_verdict'], 'alternative_beats_max_prob')

        v2 = ct.evaluate_verdicts(
            mv76_cv_error_auroc_ci_lo=0.65,
            mv76_ext_error_auroc=0.70,
            mv76_cv_delta_nll_ci_lo=0.01,
            mv76_cv_delta_nll_ci_hi=0.05,
            mv76_ext_delta_nll=0.02,
            mv76_cv_delta_kappa_70_ci_lo=-0.08,
            mv76_cv_delta_kappa_70_ci_hi=-0.01,
            mv76_ext_delta_kappa_70=-0.02,
            mv76_ext_err_70=0.25,
            mv76_ext_err_all=0.22,
            mv76_alt_scorer_deltas={'margin': (-0.01, 0.01), 'neg_entropy': (0.01, -0.01), 'neg_seed_js': (-0.03, -0.02)},
        )
        self.assertEqual(v2['error_detection_verdict'], 'confidence_flags_disagreements_moderately')
        self.assertEqual(v2['temp_scaling_verdict'], 'temp_scaling_hurts_calibration')
        self.assertEqual(v2['selective_triage_verdict'], 'triage_hurts_or_fails_externally')
        self.assertEqual(v2['scorer_comparison_verdict'], 'max_prob_matches_or_beats_alternatives')

        v3 = ct.evaluate_verdicts(
            mv76_cv_error_auroc_ci_lo=0.55,
            mv76_ext_error_auroc=0.58,
            mv76_cv_delta_nll_ci_lo=-0.02,
            mv76_cv_delta_nll_ci_hi=0.02,
            mv76_ext_delta_nll=-0.01,
            mv76_cv_delta_kappa_70_ci_lo=-0.01,
            mv76_cv_delta_kappa_70_ci_hi=0.05,
            mv76_ext_delta_kappa_70=0.02,
            mv76_ext_err_70=0.18,
            mv76_ext_err_all=0.22,
            mv76_alt_scorer_deltas={'margin': (None, 0.01), 'neg_entropy': (0.0, 0.0), 'neg_seed_js': (None, None)},
        )
        self.assertEqual(v3['error_detection_verdict'], 'confidence_weak_or_uninformative')
        self.assertEqual(v3['temp_scaling_verdict'], 'temp_scaling_neutral_or_mixed')
        self.assertEqual(v3['selective_triage_verdict'], 'triage_marginal_or_mixed')
        self.assertEqual(v3['scorer_comparison_verdict'], 'max_prob_matches_or_beats_alternatives')

    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root)
            # Strip ALL label fields from both table_compat.jsonl files and update plan/expected hashes
            # to prove freeze() and verify_freeze() never inspect role/agreed_role/marks/agreed_marks.
            for tbl_path, is_mv75 in (
                (fx['mv75_dir'] / 'table_compat.jsonl', True),
                (fx['mv82_dir'] / 'table_compat.jsonl', False),
            ):
                stripped = []
                for line in tbl_path.read_text(encoding='utf-8').splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    for k in ('role', 'agreed_role', 'marks', 'agreed_marks'):
                        obj.pop(k, None)
                    stripped.append(obj)
                _write_jsonl(tbl_path, stripped)
                if is_mv75:
                    p75 = json.loads((fx['mv75_dir'] / 'plan.json').read_text(encoding='utf-8'))
                    p75['files_sha256']['table'] = _sha256(tbl_path)
                    _write_json(fx['mv75_dir'] / 'plan.json', p75)
                    pred75 = json.loads((fx['mv75_dir'] / 'predictions.json').read_text(encoding='utf-8'))
                    pred75['plan_sha256'] = _sha256(fx['mv75_dir'] / 'plan.json')
                    _write_json(fx['mv75_dir'] / 'predictions.json', pred75)
                    fx['expected_sha']['mv75']['table_compat.jsonl'] = _sha256(tbl_path)
                    fx['expected_sha']['mv75']['plan.json'] = _sha256(fx['mv75_dir'] / 'plan.json')
                    fx['expected_sha']['mv75']['predictions.json'] = _sha256(fx['mv75_dir'] / 'predictions.json')
                else:
                    fx['expected_sha']['mv82']['table_compat.jsonl'] = _sha256(tbl_path)

            out_dir = root / 'out_mv89'
            rec_path = root / 'prereg.json'

            def _forbid_np_load(*_args, **_kwargs):
                raise AssertionError('np.load MUST NOT be called during Step 1 freeze/verify-freeze')

            with mock.patch('numpy.load', side_effect=_forbid_np_load):
                frz_res = ct.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
                self.assertEqual(frz_res['files'], ['freeze.json'])
                self.assertFalse(frz_res['step2_run'])
                self.assertFalse(frz_res['predictions_npz_loaded'])
                self.assertFalse(frz_res['labels_inspected'])
                self.assertEqual(frz_res['cloud_spend_usd'], 0.0)

                vf_res = ct.verify_freeze(
                    out=out_dir,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
                self.assertTrue(vf_res['ok'])
                self.assertEqual(vf_res['files'], ['freeze.json'])
                self.assertFalse(vf_res['step2_run'])
                self.assertFalse(vf_res['predictions_npz_loaded'])
                self.assertFalse(vf_res['labels_inspected'])

    def test_synthetic_end_to_end_run_oof_leakage_free(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, seed=99, mv76_use_slice=True)
            out_dir = root / 'out_mv89'
            rec_path = root / 'prereg.json'

            ct.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out_dir,
                record_path=rec_path,
                expected_sha256=fx['expected_sha'],
            )
            res = ct.run(
                out=out_dir,
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=rec_path,
                expected_sha256=fx['expected_sha'],
                bootstrap_draws=80,
            )
            self.assertEqual(res['row'], ct.ROW)
            self.assertEqual(res['gate'], ct.GATE)
            self.assertTrue((out_dir / 'results.json').is_file())

            for model_key in ('mv75', 'mv76'):
                for split_key in ('cv', 'external'):
                    blk = res['models'][model_key][split_key]
                    # Temperature scaling
                    ts = blk['temperature_scaling']
                    self.assertEqual(len(ts['fold_temperatures']), 5)
                    self.assertIsNotNone(ts['raw']['nll']['figure'])
                    self.assertIsNotNone(ts['oof_temp_scaled']['nll']['figure'])
                    self.assertIsNotNone(ts['delta']['nll']['figure'])
                    # Error detection across all 4 scorers
                    for sc in ct.SCORERS:
                        ed = blk['error_detection'][sc]
                        self.assertGreater(ed['error_auroc']['figure'], 0.60)
                        self.assertIsNotNone(ed['error_pr_auc']['figure'])
                        # Selective triage
                        st = blk['selective_triage'][sc]
                        self.assertGreaterEqual(st['e_aurc']['figure'], 0.0)
                        self.assertIn('0.70', st['coverage_curve'])
                        self.assertIn('g04_10pct_policy', st)
                        self.assertEqual(len(st['g04_10pct_policy']['fold_taus']), 5)
                    # Secondary LLM disagreement triage
                    for sc in ct.SCORERS:
                        ld = blk['llm_disagreement_triage'][sc]
                        self.assertIsNotNone(ld['llm_disagreement_auroc']['figure'])

            # Paired MV-76 minus MV-75 comparisons
            for split_key in ('cv', 'external'):
                diff = res['paired_mv76_minus_mv75'][split_key]
                for metric in (
                    'error_auroc', 'ece_scaled', 'nll_scaled', 'aurc',
                    'err_accepted@0.70', 'kappa_accepted@0.70',
                    'err_accepted@0.80', 'kappa_accepted@0.80',
                ):
                    self.assertIn(metric, diff)
                    self.assertIsNotNone(diff[metric]['figure'])

            # Verify fold-0 temperature & cutoffs depend strictly on folds != 0 (zero leakage):
            # Re-fitting with fold-0 rows corrupted must yield identical T_0 and tau_0(cov).
            cv_recs, cv_starts = ct._load_role_records(
                fx['mv75_dir'] / 'sections_compat.jsonl',
                fx['mv75_dir'] / 'table_compat.jsonl',
                fold_key='fold',
                role_classes=ROLES,
                source_kind='mv75',
            )
            ev_idx = [cv_starts[(r['doc'], r['section'])] + r['sentence'] for r in cv_recs]
            p76_s = ct._load_role_seed_probs(
                fx['mv76_dir'] / 'predictions.npz',
                expected_rows=len(cv_recs),
                eval_indices=ev_idx,
                label='test_mv76',
            )
            ag_m = np.array([r['y_true'] is not None for r in cv_recs], dtype=bool)
            y_ag = np.array([r['y_true'] for r in cv_recs if r['y_true'] is not None], dtype=np.int64)
            f_ag = np.array([r['fold'] for r in cv_recs if r['y_true'] is not None], dtype=np.int64)
            p_bar_ag = np.mean(p76_s, axis=0)[ag_m]
            sc_ag = ct.compute_confidence_scores(p76_s)['max_prob'][ag_m]
            err_ag = (np.argmax(p_bar_ag, axis=1) != y_ag).astype(np.int8)

            tf_orig = ct.fit_temperature_oof(p_bar_ag, y_ag, f_ag, n_folds=5)
            co_orig = ct._fit_oof_triage_cutoffs(sc_ag, err_ag, f_ag, n_folds=5)

            y_mut = y_ag.copy()
            y_mut[f_ag == 0] = (y_mut[f_ag == 0] + 3) % 9
            sc_mut = sc_ag.copy()
            sc_mut[f_ag == 0] = 0.01
            err_mut = err_ag.copy()
            err_mut[f_ag == 0] = 1

            tf_mut = ct.fit_temperature_oof(p_bar_ag, y_mut, f_ag, n_folds=5)
            co_mut = ct._fit_oof_triage_cutoffs(sc_mut, err_mut, f_ag, n_folds=5)
            self.assertAlmostEqual(tf_orig['fold_temperatures'][0], tf_mut['fold_temperatures'][0], places=12)
            for cov_k in ('0.50', '0.70', '0.90', 'g04_10pct_policy'):
                self.assertEqual(co_orig[cov_k][0], co_mut[cov_k][0])

            # Exhaustive 4 verdicts present
            verdicts = res['verdicts']
            self.assertEqual(
                set(verdicts.keys()),
                {
                    'error_detection_verdict',
                    'temp_scaling_verdict',
                    'selective_triage_verdict',
                    'scorer_comparison_verdict',
                },
            )

    def test_fail_closed_tamper_and_bad_probs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, seed=11)
            out_dir = root / 'out_mv89'
            rec_path = root / 'prereg.json'

            ct.freeze(
                mv75_dir=fx['mv75_dir'],
                mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out_dir,
                record_path=rec_path,
                expected_sha256=fx['expected_sha'],
            )

            # 1. Extra unexpected file in out_dir fails verify_freeze
            extra = out_dir / 'rogue.txt'
            extra.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ct.verify_freeze(
                    out=out_dir,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
            extra.unlink()

            # 2. Mutated upstream file fails verify_freeze
            orig_bytes = (fx['mv75_dir'] / 'results.json').read_bytes()
            (fx['mv75_dir'] / 'results.json').write_text('{"ok": false}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ct.verify_freeze(
                    out=out_dir,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
            (fx['mv75_dir'] / 'results.json').write_bytes(orig_bytes)

            # 3. Mutated freeze.json fails verify_freeze (record freeze_sha256 mismatch)
            orig_frz = (out_dir / 'freeze.json').read_bytes()
            (out_dir / 'freeze.json').write_bytes(orig_frz + b' ')
            with self.assertRaises(SystemExit):
                ct.verify_freeze(
                    out=out_dir,
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha'],
                )
            (out_dir / 'freeze.json').write_bytes(orig_frz)

            # 4. Non-finite / bad-shape / bad-row-sum probabilities fail compute_confidence_scores
            bad_nan = np.full((3, 4, 9), 1.0 / 9.0, dtype=np.float64)
            bad_nan[0, 0, 0] = float('nan')
            with self.assertRaises(ValueError):
                ct.compute_confidence_scores(bad_nan)

            bad_shape = np.full((2, 4, 9), 1.0 / 9.0, dtype=np.float64)
            with self.assertRaises(ValueError):
                ct.compute_confidence_scores(bad_shape)

            bad_sum = np.full((3, 4, 9), 0.2, dtype=np.float64)
            with self.assertRaises(ValueError):
                ct.compute_confidence_scores(bad_sum)


if __name__ == '__main__':
    unittest.main()
