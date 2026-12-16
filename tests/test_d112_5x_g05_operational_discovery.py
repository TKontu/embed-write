"""Tests for MV-91 Step 1: D-112 5x MV-84 & BGE-M3 G-05 Operational Discovery (D-034, D-115)."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05

ROLES_9 = [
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

MARKS_9 = [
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


def _build_synthetic_mv91_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    sents_per_para: int = 3,
    dim: int = 16,
    seed: int = 91901,
    corrupt_labels_for_blindness: bool = False,
) -> dict:
    """Build a complete synthetic MV-84 + v3-units + v3-vectors fixture for MV-91 tests."""
    rng = np.random.default_rng(seed)
    mv84_dir = root / 'mv84-r313'
    mv91_out = root / 'mv91-r313'
    record_path = root / 'mv91_prereg.json'
    units_path = root / 'epistemic-corpus-v3' / 'units' / 'units-sentence.jsonl'
    vectors_dir = root / 'epistemic-dims' / 'v3-vectors'
    mv84_dir.mkdir(parents=True, exist_ok=True)
    vectors_dir.mkdir(parents=True, exist_ok=True)

    # Create distinct paragraph topic prototypes + role patterns so signals are learnable
    para_protos = rng.normal(0.0, 1.0, size=(paras_per_sec, dim))
    para_protos /= np.linalg.norm(para_protos, axis=1, keepdims=True)
    role_protos = rng.normal(0.0, 1.0, size=(8, dim))
    role_protos /= np.linalg.norm(role_protos, axis=1, keepdims=True)

    sections_rows: list[dict] = []
    table_rows: list[dict] = []
    slice_entries: dict[str, str] = {}
    units_rows: list[dict] = []
    vecs_list: list[np.ndarray] = []

    all_role_probs: list[np.ndarray] = []
    all_mark_probs: dict[str, list[np.ndarray]] = {m: [] for m in MARKS_9}

    fold_of_doc = {f'doc-{d:02d}': d % 5 for d in range(n_docs)}

    for d_idx in range(n_docs):
        doc = f'doc-{d_idx:02d}'
        fold = fold_of_doc[doc]
        doc_shift = rng.normal(0.0, 0.5, size=dim)

        for s_idx in range(sections_per_doc):
            sec = f'sec-{s_idx:02d}'
            # Choose which roles appear in this section (4-5 distinct roles per section)
            base_roles = [(s_idx + p_idx) % 8 for p_idx in range(paras_per_sec)]
            extra_role = (s_idx + paras_per_sec) % 8
            sec_proto = role_protos[base_roles[0]] * 0.5 + role_protos[base_roles[1]] * 0.5

            paragraphs: list[dict] = []
            local_sent = 0
            for p_idx in range(paras_per_sec):
                frame: list[str] = []
                p_role = base_roles[p_idx]
                for k_idx in range(sents_per_para):
                    text = f'Synthetic {doc} {sec} para {p_idx} sent {k_idx}.'
                    frame.append(text)
                    r_idx = p_role if k_idx < sents_per_para - 1 else (extra_role if p_idx == 0 else p_role)
                    r_name = ROLES_9[r_idx]

                    # Deterministic mark assignments
                    cites = 1 if (k_idx == 0 and p_idx == 0) else 0
                    hedged = 1 if (r_name == 'report_finding_or_observation' and k_idx == 1) else 0
                    boosted = 1 if (r_name == 'explain_mechanism_or_cause' and k_idx == 0) else 0
                    quant = 1 if (k_idx == 2 and p_idx == 1) else 0
                    mark_vals = {
                        'hedged': hedged,
                        'boosted': boosted,
                        'cites_source': cites,
                        'quantified': quant,
                        'evaluative': 1 if p_idx == 2 else 0,
                        'comparative_or_contrastive': 1 if s_idx % 2 == 0 else 0,
                        'scope_or_limitation': 0,
                        'causal_or_explanatory': 1 if r_name == 'explain_mechanism_or_cause' else 0,
                        'signposting_or_metadiscourse': 1 if k_idx == 0 else 0,
                    }

                    if corrupt_labels_for_blindness:
                        role_cell = {'A': 'FORBIDDEN_SENTINEL', 'B': 'FORBIDDEN_SENTINEL', 'soft': None}
                        marks_cell = {m: {'A': 'FORBIDDEN', 'B': 'FORBIDDEN', 'soft': None} for m in MARKS_9}
                    else:
                        role_cell = {'A': r_name, 'B': r_name, 'soft': {r_name: 1.0}}
                        marks_cell = {
                            m: {
                                'A': 'yes' if mark_vals[m] else 'no',
                                'B': 'yes' if mark_vals[m] else 'no',
                                'soft': 1.0 if mark_vals[m] else 0.0,
                            }
                            for m in MARKS_9
                        }

                    table_rows.append({
                        'doc': doc,
                        'section': sec,
                        'sentence': local_sent,
                        'area': 'area-a',
                        'use': 'main',
                        'counts': True,
                        'top_up': [],
                        'fold': fold,
                        'role': role_cell,
                        'marks': marks_cell,
                    })
                    slice_entries[f'{doc}\t{sec}\t{local_sent}'] = 'mv67'

                    # Soft student probs aligned with ground truth + small noise
                    logits = np.full(9, -2.0, dtype=np.float64)
                    logits[r_idx] = 2.5
                    logits += rng.normal(0.0, 0.25, size=9)
                    logits -= logits.max()
                    probs = np.exp(logits)
                    probs /= probs.sum()
                    all_role_probs.append(probs)

                    for m in MARKS_9:
                        p_yes = 0.85 if mark_vals[m] else 0.10
                        p_yes = float(np.clip(p_yes + rng.normal(0.0, 0.04), 0.01, 0.99))
                        all_mark_probs[m].append(np.array([1.0 - p_yes, p_yes], dtype=np.float64))

                    # Vector = doc_shift + strong paragraph prototype + section role prototype + noise
                    vec = doc_shift + 2.0 * para_protos[p_idx] + 1.0 * sec_proto + rng.normal(0.0, 0.2, size=dim)
                    units_rows.append({
                        'area': 'area-a',
                        'doc': f'Title {doc}',
                        'doc_id': doc,
                        'members': [],
                        'pos': 0.5,
                        'text': text,
                        'type': 'sentence',
                    })
                    vecs_list.append(vec.astype(np.float32))
                    local_sent += 1

                paragraphs.append({'text': ' '.join(frame), 'frame': frame})

            sections_rows.append({
                'area': 'area-a',
                'doc': doc,
                'heading': f'Heading {s_idx}',
                'paragraphs': paragraphs,
                'section': sec,
                'use': 'main',
            })

        # Add 2 background sentences per doc so doc-mean differs from eval-only mean
        for bg_i in range(2):
            units_rows.append({
                'area': 'area-a',
                'doc': f'Title {doc}',
                'doc_id': doc,
                'members': [],
                'pos': 0.1,
                'text': f'Background sentence {doc} {bg_i}.',
                'type': 'sentence',
            })
            vecs_list.append((doc_shift + rng.normal(0.0, 0.2, size=dim)).astype(np.float32))

    _write_jsonl(mv84_dir / 'sections_compat.jsonl', sections_rows)
    _write_jsonl(mv84_dir / 'table_compat.jsonl', table_rows)
    _write_json(mv84_dir / 'slice_map.json', {'entries': slice_entries, 'total': len(slice_entries)})

    total_sents = len(all_role_probs)
    plan_doc = {
        'roles': ROLES_9,
        'marks': MARKS_9,
        'active_heads': ['role', *MARKS_9],
        'heads': {
            'role': {'classes': ROLES_9},
            'marks': {m: {'classes': ['no', 'yes']} for m in MARKS_9},
        },
        'folds': 5,
        'eval_sentences': total_sents,
        'total_sentences': total_sents,
        'fold_of_doc': fold_of_doc,
    }
    _write_json(mv84_dir / 'plan.json', plan_doc)
    plan_sha = _sha256_file(mv84_dir / 'plan.json')

    _write_json(mv84_dir / 'freeze.json', {'row': 'MV-84', 'plan_sha256': plan_sha})
    _write_json(
        mv84_dir / 'predictions.json',
        {
            'plan_sha256': plan_sha,
            'selected_models': {'shared__role': {str(f): [{'seed': 84001 + i} for i in range(3)] for f in range(5)}},
        },
    )

    npz_dict: dict[str, np.ndarray] = {}
    role_mat = np.stack(all_role_probs, axis=0)  # (N, 9)
    npz_dict['shared__role'] = np.stack([role_mat, role_mat, role_mat], axis=0)  # (3, N, 9)
    for m in MARKS_9:
        m_mat = np.stack(all_mark_probs[m], axis=0)  # (N, 2)
        npz_dict[f'shared__{m}'] = np.stack([m_mat, m_mat, m_mat], axis=0)  # (3, N, 2)
    np.savez(mv84_dir / 'predictions.npz', **npz_dict)

    _write_jsonl(units_path, units_rows)
    vec_npy = vectors_dir / 'vectors-sentence.npy'
    np.save(vec_npy, np.stack(vecs_list, axis=0).astype(np.float32))
    _write_json(
        vectors_dir / 'vectors-sentence.json',
        {
            'units_sha256': _sha256_file(units_path),
            'vectors_sha256': _sha256_file(vec_npy),
            'model': 'BAAI/bge-m3',
            'done': len(units_rows),
        },
    )

    expected_sha256 = {
        'mv84': {name: _sha256_file(mv84_dir / name) for name in g05.MV84_FILES},
        'v3_units': {'units-sentence.jsonl': _sha256_file(units_path)},
        'v3_vectors': {
            'vectors-sentence.npy': _sha256_file(vec_npy),
            'vectors-sentence.json': _sha256_file(vectors_dir / 'vectors-sentence.json'),
        },
    }

    return {
        'mv84_dir': mv84_dir,
        'mv91_out': mv91_out,
        'record_path': record_path,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'expected_sha256': expected_sha256,
        'total_sents': total_sents,
        'n_docs': n_docs,
    }


class TestMV91G05OperationalDiscovery(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv91_fixture(Path(td), corrupt_labels_for_blindness=True)
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz_res = g05.freeze(
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    out=fx['mv91_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertEqual(frz_res['files'], ['freeze.json'])
                self.assertIs(frz_res['step2_run'], False)
                self.assertIs(frz_res['predictions_npz_loaded'], False)
                self.assertIs(frz_res['vectors_npy_loaded'], False)
                self.assertIs(frz_res['labels_inspected'], False)
                self.assertEqual(frz_res['cloud_spend_usd'], 0.0)

                ver_res = g05.verify_freeze(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertIs(ver_res['ok'], True)
                self.assertEqual(sorted(p.name for p in fx['mv91_out'].iterdir()), ['freeze.json'])

    def test_part_a_operational_placement_oof_thresholds_and_hybrid(self) -> None:
        rng = np.random.default_rng(91011)
        n_docs = 10
        dim = 12
        all_docs = [f'doc-{d:02d}' for d in range(n_docs)]
        fold_of_doc = {d: i % 5 for i, d in enumerate(all_docs)}

        # Construct sections where home paragraph has tight vectors & distinct role probs
        p_protos = np.eye(3, dim)
        eligible_sections = []
        for d_idx, doc in enumerate(all_docs):
            for s_idx in range(2):
                paras: dict[int, list[dict]] = {}
                for p_idx in range(3):
                    recs = []
                    for k_idx in range(3):
                        vec = p_protos[p_idx] * 3.0 + rng.normal(0.0, 0.1, size=dim)
                        role_p8 = np.full(8, 0.02, dtype=np.float64)
                        role_p8[p_idx] = 0.86
                        recs.append({
                            'doc': doc,
                            'section': f'sec-{s_idx}',
                            'para_idx': p_idx,
                            'sent_idx': p_idx * 3 + k_idx,
                            'bge_vec': vec,
                            'role_p8': role_p8,
                        })
                    paras[p_idx] = recs
                eligible_sections.append(((doc, f'sec-{s_idx}'), paras))

        res = g05.evaluate_part_a_placement(
            eligible_sections,
            all_docs=all_docs,
            fold_of_doc=fold_of_doc,
            bootstrap_draws=200,
            bootstrap_seed=g05.PART_A_SEED,
        )
        for task_key in ('task_a1_1to1', 'task_a2_full_enum'):
            self.assertIn(task_key, res)
            task = res[task_key]
            for arm in ('bge_centred_loo', 'mv84_role_loo', 'hybrid_oof'):
                m = task['arms'][arm]
                for metric in (
                    'precision_at_r50',
                    'recall_at_r50',
                    'unperturbed_ff_per_doc_at_r50',
                    'recall_at_1ff',
                    'max_recall_at_1ff_per_doc',
                    'precision_at_1ff',
                    'realized_ff_per_doc_at_1ff',
                    'pr_auc',
                    'roc_auc',
                ):
                    self.assertIn(metric, m)
                    self.assertTrue(math.isfinite(m[metric]['figure']))
                self.assertGreater(m['pr_auc']['figure'], 0.85)
                self.assertGreater(m['roc_auc']['figure'], 0.85)
                self.assertGreaterEqual(m['precision_at_r50']['figure'], 0.70)
                self.assertLessEqual(m['unperturbed_ff_per_doc_at_r50']['figure'], 1.0)
            self.assertEqual(len(task['hybrid_oof_folds']), 5)
            for f_info in task['hybrid_oof_folds'].values():
                self.assertIn(round(f_info['w_star'], 2), g05.HYBRID_W_GRID)

    def test_part_b_woodbury_parity_and_missing_move_metrics(self) -> None:
        rng = np.random.default_rng(91022)
        X = rng.normal(0.0, 0.5, size=(40, 128))
        y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.3, size=40) > 0.0).astype(np.float64)
        lam = np.full(128, 10.0, dtype=np.float64)
        lam[0] = 1.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            m_primal = g05.fit_logistic_l2(X, y, lam=lam, solver='primal')
            m_woodbury = g05.fit_logistic_l2(X, y, lam=lam, solver='woodbury')
            X_big = rng.normal(0.0, 0.05, size=(64, 1025))
            X_big[:, 0] = rng.normal(0.0, 1.0, size=64)
            y_big = (X_big[:, 0] > 0.0).astype(np.float64)
            lam_big = np.full(1025, 10.0, dtype=np.float64)
            lam_big[0] = 1.0
            m_big = g05.fit_logistic_l2(X_big, y_big, lam=lam_big, solver='auto')

        self.assertEqual(len(caught), 0, f'Unexpected RuntimeWarnings: {caught}')
        self.assertTrue(m_primal['converged'])
        self.assertTrue(m_woodbury['converged'])
        self.assertTrue(m_big['converged'])
        self.assertLessEqual(m_primal['grad_norm'], 1e-12)
        self.assertLessEqual(m_woodbury['grad_norm'], 1e-12)
        self.assertLessEqual(m_big['grad_norm'], 1e-12)
        self.assertAlmostEqual(m_primal['b'], m_woodbury['b'], places=10)
        self.assertTrue(np.allclose(m_primal['w'], m_woodbury['w'], atol=1e-10))

        # Full Part B synthetic pipeline
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv91_fixture(Path(td), n_docs=10, sections_per_doc=4, dim=16, seed=91023)
            g05.freeze(
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv91_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            with warnings.catch_warnings(record=True) as w_run:
                warnings.simplefilter('always', RuntimeWarning)
                res = g05.run(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=100,
                )
            self.assertEqual(len(w_run), 0, f'Unexpected RuntimeWarnings in run: {w_run}')
            part_b = res['part_b_missing_move']
            for fold_k, finfo in part_b['hybrid_oof_folds'].items():
                self.assertIn('w_star_lift', finfo)
                self.assertIn(round(finfo['w_star_lift'], 2), g05.HYBRID_W_GRID)
                self.assertIn('mu_lift_move', finfo)
                self.assertIn('sigma_lift_move', finfo)
                self.assertIn('mu_lift_bge', finfo)
                self.assertIn('sigma_lift_bge', finfo)
            for view in ('raw_prob', 'log_odds_lift'):
                self.assertIn(view, part_b)
                for arm in ('length_base_rate', 'mv84_move_cooc', 'mv84_move_plus_marks', 'bge_topic', 'hybrid_oof'):
                    m = part_b[view]['arms'][arm]
                    for metric in (
                        'precision_at_r50',
                        'recall_at_r50',
                        'unperturbed_ff_per_doc_at_r50',
                        'recall_at_1ff',
                        'max_recall_at_1ff_per_doc',
                        'pr_auc',
                        'roc_auc',
                    ):
                        self.assertIn(metric, m)
                        self.assertIsNotNone(m[metric]['figure'])

    def test_part_b_hybrid_oof_lift_view_uses_lift_stats(self) -> None:
        # With paras_per_sec=2 (3 roles per section out of 8), role base rates are < 0.5
        # so inner-LOFO lifts = logit - logit(base_r) have distinct mean/std from raw logits.
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv91_fixture(
                Path(td), n_docs=10, sections_per_doc=3, paras_per_sec=2, sents_per_para=2, dim=12, seed=91029,
            )
            recs, all_docs, fold_of_doc = g05._load_mv84_aligned_records(
                fx['mv84_dir'], fx['units_path'], fx['vectors_dir'], ROLES_9, MARKS_9,
            )
            by_sec: dict[tuple[str, str], list[dict]] = {}
            for r in recs:
                by_sec.setdefault((r['doc'], r['section']), []).append(r)
            sections_mv84 = []
            sections_teacher = []
            for (doc, sec), srecs in sorted(by_sec.items()):
                fold = srecs[0]['fold']
                mv_sub = [
                    {**r, 'hard_role_idx': r['mv84_role_idx']}
                    for r in srecs if r['mv84_role_idx'] < g05.SUBSTANTIVE_ROLES
                ]
                sections_mv84.append({
                    'doc': doc, 'section': sec, 'fold': fold,
                    'recs': mv_sub, 'm_set': frozenset(r['hard_role_idx'] for r in mv_sub),
                })
                t_sub = [
                    {**r, 'hard_role_idx': r['teacher_role_idx']}
                    for r in srecs if r['teacher_role_idx'] is not None and r['teacher_role_idx'] < g05.SUBSTANTIVE_ROLES
                ]
                sections_teacher.append({
                    'doc': doc, 'section': sec, 'fold': fold,
                    'recs': t_sub, 'm_set': frozenset(r['hard_role_idx'] for r in t_sub),
                })

            part_b = g05.evaluate_part_b_missing_move(
                sections_mv84, sections_teacher,
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=5, bootstrap_draws=50, bootstrap_seed=g05.PART_B_SEED,
            )
            self.assertEqual(len(part_b['hybrid_oof_folds']), 5)
            for finfo in part_b['hybrid_oof_folds'].values():
                self.assertIn(round(finfo['w_star_lift'], 2), g05.HYBRID_W_GRID)
                self.assertGreater(abs(finfo['mu_lift_move'] - finfo['mu_move']), 0.3)
                self.assertGreater(abs(finfo['mu_lift_bge'] - finfo['mu_bge']), 0.3)
                self.assertGreater(finfo['sigma_lift_move'], 0.0)
                self.assertGreater(finfo['sigma_lift_bge'], 0.0)

    def test_part_c_derived_writer_signals_exact_rules(self) -> None:
        # Paragraph 0 of doc-00 sec-00: 5 sentences testing +-2 neighbor suppression
        # i=0: finding, uncited, unhedged; i=2 has cites_source=1 (distance 2) -> SUPPRESSED
        # i=1: other
        # i=2: other, cites_source=1
        # i=3: other
        # i=4: other
        # i=5: finding, uncited, unhedged; nearest cite/quant is i=2 (distance 3 > 2) -> FIRES unsupported!
        # Paragraph 1 of doc-00 sec-00:
        # i=0: finding, hedged=1 -> provides hedged finding in section!
        # i=1: interpret_or_conclude, boosted=1 -> FIRES overreach!
        # Paragraph 0 of doc-01 sec-00 (no hedged finding in section):
        # i=0: interpret_or_conclude, boosted=1 -> does NOT fire overreach!
        records = [
            # doc-00, sec-00, para 0
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 1, 'fold': 0,
             'teacher_role': 'other', 'mv84_role': 'other',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 2, 'fold': 0,
             'teacher_role': 'other', 'mv84_role': 'other',
             'teacher_marks': {'cites_source': 1, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.9, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 3, 'fold': 0,
             'teacher_role': 'other', 'mv84_role': 'other',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 4, 'fold': 0,
             'teacher_role': 'other', 'mv84_role': 'other',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 5, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            # doc-00, sec-00, para 1 (i=0 is hedged & quantified finding -> suppresses unsupported on i=1, enables overreach on i=1)
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 1, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 1, 'quantified': 1, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.9, 'quantified': 0.9, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 1, 'in_para_idx': 1, 'fold': 0,
             'teacher_role': 'interpret_or_conclude', 'mv84_role': 'interpret_or_conclude',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 1},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.9}},
            # doc-01, sec-00, para 0 (no hedged finding in section)
            {'doc': 'doc-01', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 0, 'fold': 1,
             'teacher_role': 'interpret_or_conclude', 'mv84_role': 'interpret_or_conclude',
             'teacher_marks': {'cites_source': 1, 'hedged': 0, 'quantified': 0, 'boosted': 1},
             'mv84_mark_probs': {'cites_source': 0.9, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.9}},
        ]
        res = g05.evaluate_part_c_derived_signals(
            records,
            all_docs=['doc-00', 'doc-01'],
            n_folds=2,
            bootstrap_draws=100,
            bootstrap_seed=g05.PART_C_SEED,
        )
        # In doc-00: i=5 fires unsupported (1 total); i=1 para 1 fires overreach (1 total).
        # In doc-01: 0 unsupported (cites_source=1), 0 overreach (no hedged finding).
        unsup_t = res['unsupported']['teacher']
        unsup_m = res['unsupported']['mv84_050']
        self.assertEqual(unsup_t['total_flags'], 1)
        self.assertEqual(unsup_m['total_flags'], 1)
        self.assertAlmostEqual(unsup_m['flags_per_doc']['mean'], 0.5, places=6)
        self.assertAlmostEqual(res['unsupported']['mv84_050_vs_teacher']['kappa']['figure'], 1.0, places=6)
        self.assertAlmostEqual(res['unsupported']['mv84_050_vs_teacher']['precision']['figure'], 1.0, places=6)
        self.assertAlmostEqual(res['unsupported']['mv84_050_vs_teacher']['recall']['figure'], 1.0, places=6)

        over_t = res['overreach']['teacher']
        over_m = res['overreach']['mv84_050']
        self.assertEqual(over_t['total_flags'], 1)
        self.assertEqual(over_m['total_flags'], 1)
        self.assertAlmostEqual(res['overreach']['mv84_050_vs_teacher']['kappa']['figure'], 1.0, places=6)

    def test_part_c_non_contiguous_in_para_idx_support_window(self) -> None:
        # Paragraph 0: eval sentences at in_para_idx=0 and in_para_idx=4 (gap of 3 non-eval sentences).
        # Distance |4 - 0| = 4 > 2 must NOT suppress sentence 0.
        # Paragraph 1: eval sentences at in_para_idx=0 and in_para_idx=2.
        # Distance |2 - 0| = 2 <= 2 MUST suppress sentence 0.
        records = [
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 4, 'fold': 0,
             'teacher_role': 'other', 'mv84_role': 'other',
             'teacher_marks': {'cites_source': 1, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.9, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 1, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 1, 'in_para_idx': 2, 'fold': 0,
             'teacher_role': 'other', 'mv84_role': 'other',
             'teacher_marks': {'cites_source': 1, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.9, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
        ]
        unsup_t, _ = g05._fire_derived_rules(
            records,
            role_getter=lambda r: r['teacher_role'],
            mark_getter=lambda r, m: r['teacher_marks'].get(m),
        )
        self.assertEqual(unsup_t.tolist(), [1, 0, 0, 0])

    def test_part_c_disagreed_teacher_rows_excluded_from_primary_agreement(self) -> None:
        records = [
            # Agreed positive unsupported (doc-00, para 0)
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            # Agreed negative (hedged finding -> enables overreach in sec-00)
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 1, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': 0, 'hedged': 1, 'quantified': 1, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.9, 'quantified': 0.9, 'boosted': 0.1}},
            # Agreed positive overreach
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 1, 'in_para_idx': 1, 'fold': 0,
             'teacher_role': 'explain_mechanism_or_cause', 'mv84_role': 'explain_mechanism_or_cause',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 1},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.9}},
            # Disagreed teacher role (None) where MV-84 fires unsupported AND overreach
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 2, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': None, 'mv84_role': 'explain_mechanism_or_cause',
             'teacher_marks': {'cites_source': 0, 'hedged': 0, 'quantified': 0, 'boosted': 1},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.9}},
            # Disagreed teacher cites_source (None) where MV-84 fires unsupported
            {'doc': 'doc-01', 'section': 'sec-00', 'para_idx': 0, 'in_para_idx': 0, 'fold': 1,
             'teacher_role': 'report_finding_or_observation', 'mv84_role': 'report_finding_or_observation',
             'teacher_marks': {'cites_source': None, 'hedged': 0, 'quantified': 0, 'boosted': 0},
             'mv84_mark_probs': {'cites_source': 0.1, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.1}},
            # Disagreed teacher boosted (None) where MV-84 fires overreach (in sec-00 of doc-00)
            {'doc': 'doc-00', 'section': 'sec-00', 'para_idx': 3, 'in_para_idx': 0, 'fold': 0,
             'teacher_role': 'propose_or_recommend', 'mv84_role': 'propose_or_recommend',
             'teacher_marks': {'cites_source': 1, 'hedged': 0, 'quantified': 0, 'boosted': None},
             'mv84_mark_probs': {'cites_source': 0.9, 'hedged': 0.1, 'quantified': 0.1, 'boosted': 0.9}},
        ]
        res = g05.evaluate_part_c_derived_signals(
            records,
            all_docs=['doc-00', 'doc-01'],
            n_folds=2,
            bootstrap_draws=50,
            bootstrap_seed=g05.PART_C_SEED,
        )
        # Unsupported: 4 agreed rows (rows 0, 1, 2, 5); rows 3 (role=None) and 4 (cites=None) excluded from primary
        u = res['unsupported']
        self.assertEqual(u['n_total_eval'], 6)
        self.assertEqual(u['n_agreed_eval'], 4)
        self.assertEqual(u['mv84_050']['n_sentences'], 6)
        self.assertEqual(u['mv84_050']['total_flags'], 3)  # rows 0, 3, 4
        self.assertEqual(u['mv84_050_vs_teacher']['n_sentences'], 4)
        self.assertAlmostEqual(u['mv84_050_vs_teacher']['precision']['figure'], 1.0, places=6)
        self.assertAlmostEqual(u['mv84_050_vs_teacher']['kappa']['figure'], 1.0, places=6)
        # Secondary all_eval_vs_teacher includes all 6 rows and has lower precision (1/3)
        self.assertEqual(u['all_eval_vs_teacher']['n_sentences'], 6)
        self.assertLess(u['all_eval_vs_teacher']['precision']['figure'], 0.5)

        # Overreach: 4 agreed rows (rows 0, 1, 2, 4); rows 3 (role=None) and 5 (boosted=None) excluded from primary
        o = res['overreach']
        self.assertEqual(o['n_total_eval'], 6)
        self.assertEqual(o['n_agreed_eval'], 4)
        self.assertEqual(o['mv84_050']['total_flags'], 3)  # rows 2, 3, 5
        self.assertEqual(o['mv84_050_vs_teacher']['n_sentences'], 4)
        self.assertAlmostEqual(o['mv84_050_vs_teacher']['precision']['figure'], 1.0, places=6)
        self.assertAlmostEqual(o['mv84_050_vs_teacher']['kappa']['figure'], 1.0, places=6)
        self.assertEqual(o['all_eval_vs_teacher']['mv84_050']['n_sentences'], 6)
        self.assertLess(o['all_eval_vs_teacher']['mv84_050']['precision']['figure'], 0.5)

    def test_teacher_schema_ab_disagreements_and_npz_shape_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv91_fixture(Path(td), n_docs=5, sections_per_doc=2, paras_per_sec=2, sents_per_para=2, dim=8)
            # Inject teacher A!=B disagreement on row 0 (role & cites_source)
            tbl_path = fx['mv84_dir'] / 'table_compat.jsonl'
            rows = [json.loads(line) for line in tbl_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            rows[0]['role'] = {'A': ROLES_9[0], 'B': ROLES_9[1], 'soft': {ROLES_9[0]: 0.5, ROLES_9[1]: 0.5}}
            rows[0]['marks']['cites_source'] = {'A': 'yes', 'B': 'no', 'soft': 0.5}
            _write_jsonl(tbl_path, rows)

            recs, _docs, _folds = g05._load_mv84_aligned_records(
                fx['mv84_dir'], fx['units_path'], fx['vectors_dir'], ROLES_9, MARKS_9,
            )
            self.assertIsNone(recs[0]['teacher_role'])
            self.assertIsNone(recs[0]['teacher_role_idx'])
            self.assertIsNone(recs[0]['teacher_marks']['cites_source'])
            self.assertIsNotNone(recs[1]['teacher_role'])
            self.assertIn(recs[1]['teacher_marks']['cites_source'], (0, 1))

            # Fail-closed when mark array in predictions.npz has wrong shape[0] or shape[2] != 2
            npz_path = fx['mv84_dir'] / 'predictions.npz'
            with np.load(npz_path) as orig_npz:
                bad_npz = {k: np.array(orig_npz[k]) for k in orig_npz.files}
            bad_npz['shared__hedged'] = bad_npz['shared__hedged'][:2]  # K=2 != 3
            np.savez(npz_path, **bad_npz)
            with self.assertRaises(SystemExit):
                g05._load_mv84_aligned_records(
                    fx['mv84_dir'], fx['units_path'], fx['vectors_dir'], ROLES_9, MARKS_9,
                )

            # Restore npz and test fail-closed when zero agreed teacher roles exist
            with np.load(npz_path) as orig_npz:
                restored = {k: np.array(orig_npz[k]) for k in orig_npz.files}
            restored['shared__hedged'] = np.concatenate(
                [restored['shared__hedged'], restored['shared__hedged'][:1]], axis=0,
            )
            np.savez(npz_path, **restored)
            for r in rows:
                r['role'] = {'A': ROLES_9[0], 'B': ROLES_9[1], 'soft': None}
            _write_jsonl(tbl_path, rows)
            with self.assertRaises(SystemExit):
                g05._load_mv84_aligned_records(
                    fx['mv84_dir'], fx['units_path'], fx['vectors_dir'], ROLES_9, MARKS_9,
                )

    def test_evaluate_verdicts_all_branches(self) -> None:
        def _arm(p50: float, r50: float, ff50: float, pr: float) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
                'pr_auc': {'figure': pr},
            }

        def _make_inputs(a_arm: dict, b_arm: dict, b_diff_lo: float, c_ff: float, c_kappa: float) -> tuple[dict, dict, dict]:
            part_a = {
                'task_a1_1to1': {
                    'arms': {
                        'bge_centred_loo': a_arm,
                        'mv84_role_loo': _arm(0.40, 0.50, 5.0, 0.30),
                        'hybrid_oof': a_arm,
                    }
                }
            }
            part_b = {
                'raw_prob': {
                    'arms': {
                        'length_base_rate': _arm(0.30, 0.50, 8.0, 0.25),
                        'mv84_move_cooc': b_arm,
                        'mv84_move_plus_marks': _arm(0.30, 0.50, 8.0, 0.25),
                        'bge_topic': _arm(0.30, 0.50, 8.0, 0.25),
                        'hybrid_oof': _arm(0.30, 0.50, 8.0, 0.25),
                    },
                    'paired_diffs_vs_base': {
                        'mv84_move_cooc_minus_base': {'pr_auc': {'figure': 0.20, 'ci_lo': b_diff_lo, 'ci_hi': 0.30}},
                        'mv84_move_plus_marks_minus_base': {'pr_auc': {'figure': 0.0, 'ci_lo': -0.05, 'ci_hi': 0.05}},
                        'hybrid_oof_minus_base': {'pr_auc': {'figure': 0.0, 'ci_lo': -0.05, 'ci_hi': 0.05}},
                    },
                }
            }
            part_c = {
                'unsupported': {
                    'mv84_050': {'flags_per_doc': {'mean': c_ff}},
                    'mv84_050_vs_teacher': {'kappa': {'figure': c_kappa}},
                }
            }
            return part_a, part_b, part_c

        # Branch 1: all pass
        v1 = g05.evaluate_verdicts(*_make_inputs(_arm(0.75, 0.55, 0.8, 0.70), _arm(0.72, 0.52, 0.9, 0.65), 0.10, 4.0, 0.72))
        self.assertEqual(v1['placement_g05_operational_verdict'], 'placement_meets_g05_operational_bar')
        self.assertEqual(v1['missing_move_g05_operational_verdict'], 'missing_move_meets_g05_operational_bar')
        self.assertEqual(v1['derived_signals_feasibility_verdict'], 'derived_signals_actionable_and_faithful')

        # Branch 2: middle branches
        v2 = g05.evaluate_verdicts(*_make_inputs(_arm(0.75, 0.55, 2.5, 0.70), _arm(0.55, 0.52, 3.0, 0.50), 0.05, 14.0, 0.68))
        self.assertEqual(v2['placement_g05_operational_verdict'], 'placement_meets_precision_but_exceeds_ff_budget')
        self.assertEqual(v2['missing_move_g05_operational_verdict'], 'missing_move_signal_real_but_below_g05_bar')
        self.assertEqual(v2['derived_signals_feasibility_verdict'], 'derived_signals_faithful_but_high_volume')

        # Branch 3: failure branches
        v3 = g05.evaluate_verdicts(*_make_inputs(_arm(0.45, 0.55, 4.0, 0.40), _arm(0.80, 0.60, 0.5, 0.30), -0.02, 3.0, 0.45))
        self.assertEqual(v3['placement_g05_operational_verdict'], 'placement_below_g05_operational_bar')
        self.assertEqual(v3['missing_move_g05_operational_verdict'], 'missing_move_fails_g05_route_to_slow_layer')
        self.assertEqual(v3['derived_signals_feasibility_verdict'], 'derived_signals_noisy_needs_refinement')

    def test_fail_closed_verify_freeze_and_run_on_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv91_fixture(Path(td))
            g05.freeze(
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv91_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # 1. Extra file in Step 1 out dir fails verify_freeze
            stray = fx['mv91_out'] / 'stray.txt'
            stray.write_text('oops\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                g05.verify_freeze(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            stray.unlink()

            # 2. Mutated preregistration JSON fails verify_freeze & run
            orig_rec = fx['record_path'].read_text(encoding='utf-8')
            rec_obj = json.loads(orig_rec)
            rec_obj['freeze_sha256'] = '0' * 64
            _write_json(fx['record_path'], rec_obj)
            with self.assertRaises(SystemExit):
                g05.verify_freeze(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            with self.assertRaises(SystemExit):
                g05.run(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=20,
                )
            fx['record_path'].write_text(orig_rec, encoding='utf-8')

            # 2b. Mutated preregistration body (e.g. verdict_rules) with intact freeze_sha256 fails verify_freeze
            rec_obj2 = json.loads(orig_rec)
            rec_obj2['seeds']['part_a_boot'] = 999999
            _write_json(fx['record_path'], rec_obj2)
            with self.assertRaises(SystemExit):
                g05.verify_freeze(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            fx['record_path'].write_text(orig_rec, encoding='utf-8')

            # 2c. Guard freeze() against writing inside tracked repo outside output/
            with self.assertRaises(SystemExit):
                g05.freeze(
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    out=g05.mtm.REPO / 'experiments' / '_forbidden_mv91_out',
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            # 3. Mutated code_sha256 in freeze.json fails verify_freeze
            frz_path = fx['mv91_out'] / 'freeze.json'
            orig_frz = frz_path.read_text(encoding='utf-8')
            frz_obj = json.loads(orig_frz)
            frz_obj['code_sha256'][Path(g05.__file__).name] = 'f' * 64
            _write_json(frz_path, frz_obj)
            with self.assertRaises(SystemExit):
                g05.verify_freeze(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            frz_path.write_text(orig_frz, encoding='utf-8')

            # 4. Mutated upstream file fails verify_freeze & run
            (fx['mv84_dir'] / 'freeze.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                g05.verify_freeze(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            with self.assertRaises(SystemExit):
                g05.run(
                    out=fx['mv91_out'],
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=20,
                )


if __name__ == '__main__':
    unittest.main()
