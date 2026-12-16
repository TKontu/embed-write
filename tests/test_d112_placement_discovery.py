"""Tests for MV-85 Step 1: D-112 v3 Stage-1 Paragraph Move Cohesion & Misplacement Discovery (D-034)."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_placement_discovery as pd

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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def _default_marks_fn(_d: int, _s: int, _p: int, _k: int) -> dict[str, str | None]:
    return {m: 'no' for m in MARKS_9}


def _build_synthetic_fixture(
    root: Path,
    *,
    mv75_role_fn,
    mv82_role_fn,
    mv75_marks_fn=_default_marks_fn,
    mv82_marks_fn=_default_marks_fn,
    student_role_prob_fn=None,
    student_mark_prob_fn=None,
    n_docs_mv75: int = 10,
    n_docs_mv82: int = 5,
    sections_per_doc_mv75: int = 2,
    sections_per_doc_mv82: int = 3,
    para_lens_fn=None,
    inject_overlap: bool = False,
    inject_fold_mismatch: bool = False,
    inject_mv33_overlap: bool = False,
    label_sentinel: str | None = None,
) -> dict:
    """Create a complete synthetic mv75/mv76/mv78/mv82/mv33 directory tree."""
    mv75_dir = root / 'mv75'
    mv76_dir = root / 'mv76'
    mv78_dir = root / 'mv78'
    mv82_dir = root / 'mv82'
    mv33_dir = root / 'mv33'
    out_dir = root / 'mv85'
    record_path = root / 'prereg.json'

    for d in (mv75_dir, mv76_dir, mv78_dir / 'run', mv82_dir, mv33_dir):
        d.mkdir(parents=True, exist_ok=True)

    role_to_idx = {r: i for i, r in enumerate(ROLES_9)}
    if para_lens_fn is None:
        para_lens_fn = lambda _split, _d, _s: [4, 4, 4]

    def _one_hot_soft_role(role_val: str | None) -> np.ndarray:
        if role_val is None or role_val not in role_to_idx:
            return np.full(len(ROLES_9), 1.0 / len(ROLES_9), dtype=np.float64)
        v = np.full(len(ROLES_9), 0.01, dtype=np.float64)
        v[role_to_idx[role_val]] = 0.92
        return v / v.sum()

    def _default_mark_p(mark_val: str | None) -> float:
        if mark_val == 'yes':
            return 0.90
        if mark_val == 'no':
            return 0.10
        return 0.50

    # Build MV-75 sections & table
    mv75_sections: list[dict] = []
    mv75_table: list[dict] = []
    fold_of_doc: dict[str, int] = {}
    mv76_oof_role_probs: list[np.ndarray] = []
    mv76_oof_mark_probs: dict[str, list[np.ndarray]] = {m: [] for m in MARKS_9}

    for d_idx in range(n_docs_mv75):
        doc = f'doc-{d_idx:02d}'
        fold = d_idx % 5
        fold_of_doc[doc] = fold
        for s_idx in range(sections_per_doc_mv75):
            sec = f's75-{s_idx}'
            p_lens = list(para_lens_fn('mv75', d_idx, s_idx))
            paragraphs = []
            for p_idx, plen in enumerate(p_lens):
                frame = [f'Synthetic sentence {d_idx} {s_idx} {p_idx} {k}.' for k in range(plen)]
                paragraphs.append({'text': ' '.join(frame), 'frame': frame})
            mv75_sections.append({
                'area': 'area-a',
                'doc': doc,
                'heading': f'Heading {s_idx}',
                'paragraphs': paragraphs,
                'section': sec,
                'use': 'main',
            })
            sent_i = 0
            for p_idx, plen in enumerate(p_lens):
                for k_idx in range(plen):
                    role_val = mv75_role_fn(d_idx, s_idx, p_idx, k_idx)
                    marks_map = mv75_marks_fn(d_idx, s_idx, p_idx, k_idx)
                    if label_sentinel is not None and sent_i == 0:
                        role_cell = {'A': label_sentinel, 'B': label_sentinel, 'soft': None}
                    elif role_val is None:
                        role_cell = {'A': ROLES_9[0], 'B': ROLES_9[1], 'soft': None}
                    else:
                        role_cell = {'A': role_val, 'B': role_val, 'soft': {role_val: 1.0}}

                    marks_cell: dict[str, dict] = {}
                    for m in MARKS_9:
                        mv = marks_map.get(m)
                        if label_sentinel is not None and sent_i == 0:
                            marks_cell[m] = {'A': label_sentinel, 'B': label_sentinel}
                        elif mv in ('yes', 'no'):
                            marks_cell[m] = {'A': mv, 'B': mv}
                        else:
                            marks_cell[m] = {'A': 'yes', 'B': 'no'}

                    mv75_table.append({
                        'area': 'area-a',
                        'counts': True,
                        'doc': doc,
                        'fold': fold,
                        'marks': marks_cell,
                        'role': role_cell,
                        'section': sec,
                        'sentence': sent_i,
                        'top_up': [],
                        'use': 'main',
                    })
                    rp = (
                        student_role_prob_fn('mv75', d_idx, s_idx, p_idx, k_idx, role_val)
                        if student_role_prob_fn is not None
                        else _one_hot_soft_role(role_val)
                    )
                    mv76_oof_role_probs.append(np.asarray(rp, dtype=np.float64))
                    for m in MARKS_9:
                        mp = (
                            student_mark_prob_fn('mv75', d_idx, s_idx, p_idx, k_idx, m, marks_map.get(m))
                            if student_mark_prob_fn is not None
                            else _default_mark_p(marks_map.get(m))
                        )
                        mv76_oof_mark_probs[m].append(np.array([1.0 - mp, mp], dtype=np.float64))
                    sent_i += 1

    # Build MV-82 sections & table
    mv82_sections: list[dict] = []
    mv82_table: list[dict] = []
    mv82_role_probs: list[np.ndarray] = []
    mv82_mark_probs: dict[str, list[np.ndarray]] = {m: [] for m in MARKS_9}
    mv78_fold_counts = {str(f): {'documents': 0, 'stretches': 0, 'sentences': 0} for f in range(5)}
    mv82_docs_by_fold: dict[int, set[str]] = {f: set() for f in range(5)}

    for d_idx in range(n_docs_mv82):
        doc = f'doc-{d_idx:02d}'
        fold = fold_of_doc[doc]
        stored_fold = (fold + 1) % 5 if (inject_fold_mismatch and d_idx == 0) else fold
        mv82_docs_by_fold[fold].add(doc)
        for s_idx in range(sections_per_doc_mv82):
            sec = 's75-0' if (inject_overlap and d_idx == 0 and s_idx == 0) else f's82-{s_idx}'
            p_lens = list(para_lens_fn('mv82', d_idx, s_idx))
            paragraphs = []
            for p_idx, plen in enumerate(p_lens):
                frame = [f'External synthetic sentence {d_idx} {s_idx} {p_idx} {k}.' for k in range(plen)]
                paragraphs.append({'text': ' '.join(frame), 'frame': frame})
            mv82_sections.append({
                'area': 'area-a',
                'doc': doc,
                'heading': f'Ext Heading {s_idx}',
                'paragraphs': paragraphs,
                'section': sec,
                'use': 'main',
            })
            sent_i = 0
            for p_idx, plen in enumerate(p_lens):
                for k_idx in range(plen):
                    role_val = mv82_role_fn(d_idx, s_idx, p_idx, k_idx)
                    marks_map = mv82_marks_fn(d_idx, s_idx, p_idx, k_idx)
                    agreed_role = role_val
                    if label_sentinel is not None and sent_i == 0:
                        agreed_role = label_sentinel
                        role_cell = {'A': label_sentinel, 'B': label_sentinel}
                    elif role_val is None:
                        role_cell = {'A': ROLES_9[0], 'B': ROLES_9[1]}
                    else:
                        role_cell = {'A': role_val, 'B': role_val}

                    agreed_marks: dict[str, str | None] = {}
                    marks_cell = {}
                    for m in MARKS_9:
                        mv = marks_map.get(m)
                        if label_sentinel is not None and sent_i == 0:
                            agreed_marks[m] = label_sentinel
                            marks_cell[m] = {'A': label_sentinel, 'B': label_sentinel}
                        elif mv in ('yes', 'no'):
                            agreed_marks[m] = mv
                            marks_cell[m] = {'A': mv, 'B': mv}
                        else:
                            agreed_marks[m] = None
                            marks_cell[m] = {'A': 'yes', 'B': 'no'}

                    mv82_table.append({
                        'agreed_marks': agreed_marks,
                        'agreed_role': agreed_role,
                        'area': 'area-a',
                        'doc': doc,
                        'index': sent_i,
                        'marks': marks_cell,
                        'mv75_fold': stored_fold,
                        'role': role_cell,
                        'section': sec,
                        'sentence': sent_i,
                    })
                    rp = (
                        student_role_prob_fn('mv82', d_idx, s_idx, p_idx, k_idx, role_val)
                        if student_role_prob_fn is not None
                        else _one_hot_soft_role(role_val)
                    )
                    mv82_role_probs.append(np.asarray(rp, dtype=np.float64))
                    for m in MARKS_9:
                        mp = (
                            student_mark_prob_fn('mv82', d_idx, s_idx, p_idx, k_idx, m, marks_map.get(m))
                            if student_mark_prob_fn is not None
                            else _default_mark_p(marks_map.get(m))
                        )
                        mv82_mark_probs[m].append(np.array([1.0 - mp, mp], dtype=np.float64))
                    sent_i += 1

            mv78_fold_counts[str(fold)]['stretches'] += 1
            mv78_fold_counts[str(fold)]['sentences'] += sum(p_lens)

    for f in range(5):
        mv78_fold_counts[str(f)]['documents'] = len(mv82_docs_by_fold[f])

    # Write MV-75 files
    _write_jsonl(mv75_dir / 'sections_compat.jsonl', mv75_sections)
    _write_jsonl(mv75_dir / 'table_compat.jsonl', mv75_table)
    mv75_sec_sha = _sha256_file(mv75_dir / 'sections_compat.jsonl')
    mv75_tbl_sha = _sha256_file(mv75_dir / 'table_compat.jsonl')
    plan_obj = {
        'active_heads': ['role', *MARKS_9],
        'arms': ['shared', 'only:role'],
        'folds': 5,
        'roles': list(ROLES_9),
        'marks': list(MARKS_9),
        'counts': {
            'documents': n_docs_mv75,
            'sections': len(mv75_sections),
            'table_rows': len(mv75_table),
            'eval_sentences': len(mv75_table),
        },
        'files_sha256': {
            'sections': mv75_sec_sha,
            'table': mv75_tbl_sha,
        },
    }
    _write_json(mv75_dir / 'plan.json', plan_obj)
    _write_json(mv75_dir / 'results.json', {'complete': True, 'heads': {'role': {'arms': {'shared': {'figure': 0.7}}}}})

    # Write MV-76 files
    _write_json(mv76_dir / 'plan.json', plan_obj)
    mv76_plan_sha = _sha256_file(mv76_dir / 'plan.json')
    oof_npz: dict[str, np.ndarray] = {
        'shared__role': np.stack([np.asarray(mv76_oof_role_probs, dtype=np.float64)] * 3, axis=0),
    }
    for m in MARKS_9:
        oof_npz[f'shared__{m}'] = np.stack([np.asarray(mv76_oof_mark_probs[m], dtype=np.float64)] * 3, axis=0)
    np.savez(mv76_dir / 'predictions.npz', **oof_npz)
    mv76_npz_sha = _sha256_file(mv76_dir / 'predictions.npz')
    _write_json(mv76_dir / 'predictions.json', {
        'complete': True,
        'plan_sha256': mv76_plan_sha,
        'predictions_sha256': mv76_npz_sha,
        'short': [],
        'nonfinite': [],
    })
    _write_json(mv76_dir / 'results.json', {
        'complete': True,
        'plan_sha256': mv76_plan_sha,
        'predictions_sha256': mv76_npz_sha,
        'heads': {'role': {'arms': {'shared': {'figure': 0.7}}}},
    })

    # Write MV-78 files
    _write_json(mv78_dir / 'freeze.json', {
        'mv75_folds': mv78_fold_counts,
        'slice': {
            'exclusions': {
                'mv33_docs_overlap': 0,
                'test_half_docs_overlap': 0,
                'sentence_keys_overlap': 0,
            },
        },
    })
    _write_jsonl(mv78_dir / 'run' / 'table.jsonl', mv82_table)
    _write_json(mv78_dir / 'run' / 'report.json', {'overall_role_kappa': {'kappa': 0.7}})

    # Write MV-82 files
    _write_jsonl(mv82_dir / 'sections_compat.jsonl', mv82_sections)
    _write_jsonl(mv82_dir / 'table_compat.jsonl', mv82_table)
    _write_json(mv82_dir / 'freeze.json', {'row': 'MV-82', 'gate': 'd112_mv78_external_eval'})
    mv82_frz_sha = _sha256_file(mv82_dir / 'freeze.json')
    ext_npz: dict[str, np.ndarray] = {
        'shared__role': np.stack([np.asarray(mv82_role_probs, dtype=np.float64)] * 3, axis=0),
    }
    for m in MARKS_9:
        ext_npz[f'shared__{m}'] = np.stack([np.asarray(mv82_mark_probs[m], dtype=np.float64)] * 3, axis=0)
    np.savez(mv82_dir / 'mv76_predictions.npz', **ext_npz)
    mv82_npz_sha = _sha256_file(mv82_dir / 'mv76_predictions.npz')
    _write_json(mv82_dir / 'score_meta.json', {
        'complete': True,
        'freeze_sha256': mv82_frz_sha,
        'mv76_predictions_sha256': mv82_npz_sha,
        'n_eval_sentences': len(mv82_table),
    })
    _write_json(mv82_dir / 'eval_results.json', {'row': 'MV-82', 'complete': True})

    # Write MV-33 dir
    mv33_doc = 'doc-00' if inject_mv33_overlap else 'mv33-disjoint-doc'
    _write_jsonl(mv33_dir / 'sections.jsonl', [{'doc': mv33_doc, 'section': 's0', 'paragraphs': []}])

    return {
        'mv75_dir': mv75_dir,
        'mv76_dir': mv76_dir,
        'mv78_dir': mv78_dir,
        'mv82_dir': mv82_dir,
        'mv33_dir': mv33_dir,
        'out_dir': out_dir,
        'record_path': record_path,
    }


class TestD112PlacementDiscovery(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        """(a) freeze() and verify_freeze() succeed with np.load raising and never inspect/leak labels."""
        sentinel = 'SENTINEL_UNTOUCHED_PLACEMENT_LABEL_999'

        def _role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % len(ROLES_9)]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_role_fn=_role,
                mv82_role_fn=_role,
                label_sentinel=sentinel,
            )
            with mock.patch('numpy.load', side_effect=AssertionError('np.load MUST NOT be called in Step 1')):
                res = pd.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=fx['out_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
                vf = pd.verify_freeze(
                    out=fx['out_dir'],
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )

            self.assertEqual(res['files'], ['freeze.json'])
            self.assertTrue(vf['ok'])
            frz_text = (fx['out_dir'] / 'freeze.json').read_text(encoding='utf-8')
            rec_text = fx['record_path'].read_text(encoding='utf-8')
            self.assertNotIn(sentinel, frz_text)
            self.assertNotIn(sentinel, rec_text)
            frz = json.loads(frz_text)
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['predictions_npz_loaded'], False)
            self.assertIs(frz['labels_inspected'], False)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(len(frz['role_classes']), 9)
            self.assertEqual(len(frz['mark_names']), 9)

    def test_homogeneous_paragraphs_vs_shuffled_null(self) -> None:
        """(b) Homogeneous paragraphs yield high cohesion/ranking/intruder AUC; uniform/shuffled null yields ~0 / ~0.5."""
        # 1. Homogeneous paragraphs: each paragraph has its own distinct role
        def _homog_role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % len(ROLES_9)]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_role_fn=_homog_role,
                mv82_role_fn=_homog_role,
                n_docs_mv75=10,
                n_docs_mv82=5,
                sections_per_doc_mv75=3,
                sections_per_doc_mv82=3,
                para_lens_fn=lambda _sp, _d, _s: [4, 4, 4],
            )
            pd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res_h = pd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            self.assertGreater(res_h['mv75_teacher']['homogeneity']['delta_same_para']['figure'], 0.5)
            self.assertGreater(res_h['mv75_teacher']['home_ranking']['role_loo']['home_pair_acc']['figure'], 0.9)
            self.assertGreater(res_h['mv75_teacher']['planted_intruder']['role_loo']['intruder_auc']['figure'], 0.9)
            self.assertGreater(res_h['mv78_teacher']['homogeneity']['delta_same_para']['figure'], 0.5)
            self.assertGreater(res_h['mv78_teacher']['home_ranking']['role_loo']['home_pair_acc']['figure'], 0.9)
            self.assertGreater(res_h['mv78_teacher']['planted_intruder']['role_loo']['intruder_auc']['figure'], 0.9)
            self.assertEqual(res_h['verdicts']['placement_signal_verdict'], 'paragraph_move_cohesion_holds')

        # 2. Shuffled / i.i.d. uniform paragraphs
        rng_null = np.random.default_rng(202612)

        def _null_role(_d: int, _s: int, _p: int, _k: int) -> str:
            return ROLES_9[int(rng_null.integers(0, len(ROLES_9)))]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_role_fn=_null_role,
                mv82_role_fn=_null_role,
                n_docs_mv75=15,
                n_docs_mv82=5,
                sections_per_doc_mv75=4,
                sections_per_doc_mv82=4,
                para_lens_fn=lambda _sp, _d, _s: [8, 12, 16],
            )
            pd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res_n = pd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            self.assertLess(abs(res_n['mv75_teacher']['homogeneity']['delta_same_para']['figure']), 0.08)
            self.assertLess(abs(res_n['mv75_teacher']['home_ranking']['role_loo']['home_pair_acc']['figure'] - 0.5), 0.08)
            self.assertLess(abs(res_n['mv75_teacher']['planted_intruder']['role_loo']['intruder_auc']['figure'] - 0.5), 0.12)
            self.assertEqual(res_n['verdicts']['placement_signal_verdict'], 'no_paragraph_placement_signal')

    def test_marks_improve_placement_when_roles_uniform(self) -> None:
        """(c) Uniform roles across paragraphs + distinct marks per paragraph -> marks_improve_placement."""
        def _same_role(_d: int, _s: int, _p: int, _k: int) -> str:
            return ROLES_9[0]

        def _para_marks(_d: int, _s: int, p: int, _k: int) -> dict[str, str]:
            # Para 0 has marks 0..2 = yes, Para 1 has marks 3..5 = yes, Para 2 has marks 6..8 = yes
            return {m: ('yes' if (idx // 3) == (p % 3) else 'no') for idx, m in enumerate(MARKS_9)}

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_role_fn=_same_role,
                mv82_role_fn=_same_role,
                mv75_marks_fn=_para_marks,
                mv82_marks_fn=_para_marks,
                n_docs_mv75=10,
                n_docs_mv82=5,
                sections_per_doc_mv75=3,
                sections_per_doc_mv82=3,
                para_lens_fn=lambda _sp, _d, _s: [4, 4, 4],
            )
            pd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res = pd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            hr75 = res['mv75_teacher']['home_ranking']
            hr78 = res['mv78_teacher']['home_ranking']
            # Under uniform role 0 across equal-size paras, LOO home (4/12) < foreign (5/13) -> role_loo <= 0.5
            self.assertLessEqual(hr75['role_loo']['home_pair_acc']['figure'], 0.5)
            self.assertGreater(hr75['role_plus_marks_loo']['home_pair_acc']['figure'], 0.99)
            self.assertGreater(hr75['marks_minus_role']['ci_lo'], 0.4)
            self.assertGreater(hr78['marks_minus_role']['figure'], 0.4)
            self.assertEqual(res['verdicts']['marks_placement_value_verdict'], 'marks_improve_placement')

    def test_soft_student_beats_hard_student_when_argmax_collapses(self) -> None:
        """(d) Hard argmax collapses two paragraphs to role 0, while soft secondary mass distinguishes them."""
        def _same_role(_d: int, _s: int, _p: int, _k: int) -> str:
            return ROLES_9[0]

        def _soft_role_prob(_split: str, _d: int, _s: int, p: int, _k: int, _rv: str | None) -> np.ndarray:
            # Both para 0 and para 1 have argmax == role 0 (0.55),
            # but para 0 puts 0.40 on role 1 and para 1 puts 0.40 on role 2.
            v = np.full(len(ROLES_9), 0.05 / 7.0, dtype=np.float64)
            v[0] = 0.55
            v[1 + (p % 2)] = 0.40
            return v / v.sum()

        def _neutral_mark_prob(_split: str, _d: int, _s: int, _p: int, _k: int, _m: str, _mv: str | None) -> float:
            return 0.10

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_role_fn=_same_role,
                mv82_role_fn=_same_role,
                student_role_prob_fn=_soft_role_prob,
                student_mark_prob_fn=_neutral_mark_prob,
                n_docs_mv75=10,
                n_docs_mv82=5,
                sections_per_doc_mv75=2,
                sections_per_doc_mv82=3,
                para_lens_fn=lambda _sp, _d, _s: [4, 4],
            )
            pd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res = pd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            st78 = res['mv78_student']['all_student_eligible']
            hard_acc = st78['mv76_hard']['home_ranking']['role_plus_marks_loo']['home_pair_acc']['figure']
            soft_acc = st78['mv76_soft']['home_ranking']['role_plus_marks_loo']['home_pair_acc']['figure']
            diff_boot = st78['soft_minus_hard']['role_plus_marks_loo']
            # Hard argmax collapses both paras to role 0 (LOO home < foreign -> <= 0.5) while soft distinguishes them
            self.assertLessEqual(hard_acc, 0.5)
            self.assertGreater(soft_acc, 0.99)
            self.assertGreater(diff_boot['ci_lo'], 0.4)
            self.assertEqual(res['verdicts']['student_placement_transfer_verdict'], 'student_soft_transfers_and_beats_hard')

    def test_one_hot_score_role_exact_equivalence(self) -> None:
        """(e) One-hot score_role equals exact scalar math.log((c_p + 1.0) / (n_p + 9.0)) to 1e-15."""
        counts = np.array([3.0, 0.0, 2.0, 1.0, 0.0, 5.0, 0.0, 1.0, 0.0], dtype=np.float64)
        n_p = float(counts.sum())
        for r in range(9):
            q = np.zeros(9, dtype=np.float64)
            q[r] = 1.0
            got = pd.score_role(q, counts, n_p, alpha=1.0)
            expected = math.log((counts[r] + 1.0) / (n_p + 9.0))
            self.assertLessEqual(abs(got - expected), 1e-15)

    def test_eligibility_and_missing_marks_handling(self) -> None:
        """(f) Single-para sections and 1-sent paras excluded; None marks ignored cleanly without NaN or div-by-zero."""
        # Section 0: single paragraph [5] -> excluded
        # Section 1: [3, 1] -> only 1 eligible para -> excluded
        # Section 2: [3, 2, 1] -> 2 eligible paras (3 + 2 = 5 eligible sents); 1-sent para excluded
        def _para_lens(_sp: str, _d: int, s: int) -> list[int]:
            if s == 0:
                return [5]
            if s == 1:
                return [3, 1]
            return [3, 2, 1]

        def _role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % len(ROLES_9)]

        def _all_none_marks(_d: int, _s: int, _p: int, _k: int) -> dict[str, str | None]:
            return {m: None for m in MARKS_9}

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_role_fn=_role,
                mv82_role_fn=_role,
                mv75_marks_fn=_all_none_marks,
                mv82_marks_fn=_all_none_marks,
                n_docs_mv75=5,
                n_docs_mv82=5,
                sections_per_doc_mv75=3,
                sections_per_doc_mv82=3,
                para_lens_fn=_para_lens,
            )
            frz = pd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            # Only section 2 in each of 5 docs is eligible -> 5 sections, 10 paras, 25 sents
            sc82 = frz['structural_counts']['mv82']
            self.assertEqual(sc82['raw_multi_para_sections_ge2_paras_ge2_sents'], 5)
            self.assertEqual(sc82['raw_eligible_paragraphs'], 10)
            self.assertEqual(sc82['raw_eligible_sentences'], 25)

            res = pd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=100,
            )
            t78 = res['mv78_teacher']
            self.assertEqual(t78['counts']['eligible_sections'], 5)
            self.assertEqual(t78['counts']['eligible_paragraphs'], 10)
            self.assertEqual(t78['counts']['eligible_sentences'], 25)
            # With all marks None, role_plus_marks_loo must equal role_loo cleanly without NaN
            r_acc = t78['home_ranking']['role_loo']['home_pair_acc']['figure']
            rm_acc = t78['home_ranking']['role_plus_marks_loo']['home_pair_acc']['figure']
            self.assertTrue(math.isfinite(r_acc))
            self.assertTrue(math.isfinite(rm_acc))
            self.assertAlmostEqual(r_acc, rm_acc, places=12)

    def test_negative_tamper_overlap_and_fold_mismatch_refusals(self) -> None:
        """(g) Refuses SHA-256 tamper, sentence overlap, MV-33 doc overlap, and fold mismatch."""
        def _role(_d: int, _s: int, p: int, _k: int) -> str:
            return ROLES_9[p % len(ROLES_9)]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role, inject_overlap=True)
            with self.assertRaises(SystemExit):
                pd.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role, inject_fold_mismatch=True)
            with self.assertRaises(SystemExit):
                pd.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role, inject_mv33_overlap=True)
            with self.assertRaises(SystemExit):
                pd.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_role_fn=_role, mv82_role_fn=_role)
            pd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            (fx['mv82_dir'] / 'eval_results.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                pd.verify_freeze(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )
            with self.assertRaises(SystemExit):
                pd.run(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=50,
                )

    def test_evaluate_verdicts_exhaustive_and_boundaries(self) -> None:
        """(h) Exhaustive coverage of every branch & boundary value across all 3 verdict axes."""
        # 1. All positive branches
        v = pd.evaluate_verdicts(
            mv75_home_pair_ci_lo=0.551,
            mv78_home_pair_acc=0.551,
            mv78_home_pair_ci_lo=0.501,
            mv75_delta_same_para_ci_lo=0.051,
            mv78_delta_same_para_ci_lo=0.001,
            mv75_marks_minus_role_ci_lo=0.001,
            mv75_marks_minus_role_ci_hi=0.05,
            mv78_marks_minus_role_delta=0.001,
            mv78_marks_minus_role_ci_hi=0.05,
            mv78_student_soft_home_pair_ci_lo=0.551,
            mv78_student_hard_home_pair_ci_lo=0.52,
            mv78_soft_minus_hard_ci_lo=0.001,
        )
        self.assertEqual(v['placement_signal_verdict'], 'paragraph_move_cohesion_holds')
        self.assertEqual(v['marks_placement_value_verdict'], 'marks_improve_placement')
        self.assertEqual(v['student_placement_transfer_verdict'], 'student_soft_transfers_and_beats_hard')

        # 2. Strict inequality boundaries (0.55, 0.50, 0.05, 0.0 fail strict >) -> middle branches
        v = pd.evaluate_verdicts(
            mv75_home_pair_ci_lo=0.55,
            mv78_home_pair_acc=0.60,
            mv78_home_pair_ci_lo=0.55,
            mv75_delta_same_para_ci_lo=0.05,
            mv78_delta_same_para_ci_lo=0.01,
            mv75_marks_minus_role_ci_lo=0.0,
            mv75_marks_minus_role_ci_hi=0.0,
            mv78_marks_minus_role_delta=0.02,
            mv78_marks_minus_role_ci_hi=0.0,
            mv78_student_soft_home_pair_ci_lo=0.56,
            mv78_student_hard_home_pair_ci_lo=0.54,
            mv78_soft_minus_hard_ci_lo=0.0,
        )
        self.assertEqual(v['placement_signal_verdict'], 'weak_or_partial_cohesion')
        self.assertEqual(v['marks_placement_value_verdict'], 'marks_neutral_or_mixed')
        self.assertEqual(v['student_placement_transfer_verdict'], 'student_transfers_placement')

        # 3. Student transfers via hard arm alone; weak cohesion via delta_same_para alone
        v = pd.evaluate_verdicts(
            mv75_home_pair_ci_lo=0.50,
            mv78_home_pair_acc=0.50,
            mv78_home_pair_ci_lo=0.45,
            mv75_delta_same_para_ci_lo=0.001,
            mv78_delta_same_para_ci_lo=-0.01,
            mv75_marks_minus_role_ci_lo=-0.02,
            mv75_marks_minus_role_ci_hi=-0.001,
            mv78_marks_minus_role_delta=-0.01,
            mv78_marks_minus_role_ci_hi=0.01,
            mv78_student_soft_home_pair_ci_lo=0.55,
            mv78_student_hard_home_pair_ci_lo=0.551,
            mv78_soft_minus_hard_ci_lo=-0.01,
        )
        self.assertEqual(v['placement_signal_verdict'], 'weak_or_partial_cohesion')
        self.assertEqual(v['marks_placement_value_verdict'], 'marks_hurt_placement')
        self.assertEqual(v['student_placement_transfer_verdict'], 'student_transfers_placement')

        # 4. All negative / fallback branches (including None/NaN safety)
        v = pd.evaluate_verdicts(
            mv75_home_pair_ci_lo=0.50,
            mv78_home_pair_acc=0.50,
            mv78_home_pair_ci_lo=0.48,
            mv75_delta_same_para_ci_lo=0.0,
            mv78_delta_same_para_ci_lo=0.0,
            mv75_marks_minus_role_ci_lo=-0.05,
            mv75_marks_minus_role_ci_hi=0.02,
            mv78_marks_minus_role_delta=-0.03,
            mv78_marks_minus_role_ci_hi=-0.001,
            mv78_student_soft_home_pair_ci_lo=0.55,
            mv78_student_hard_home_pair_ci_lo=0.55,
            mv78_soft_minus_hard_ci_lo=0.02,
        )
        self.assertEqual(v['placement_signal_verdict'], 'no_paragraph_placement_signal')
        self.assertEqual(v['marks_placement_value_verdict'], 'marks_hurt_placement')
        self.assertEqual(v['student_placement_transfer_verdict'], 'student_weak_or_fails_placement')

        v_nan = pd.evaluate_verdicts(
            mv75_home_pair_ci_lo=None,
            mv78_home_pair_acc=math.nan,
            mv78_home_pair_ci_lo=None,
            mv75_delta_same_para_ci_lo=None,
            mv78_delta_same_para_ci_lo=None,
            mv75_marks_minus_role_ci_lo=None,
            mv75_marks_minus_role_ci_hi=None,
            mv78_marks_minus_role_delta=None,
            mv78_marks_minus_role_ci_hi=None,
            mv78_student_soft_home_pair_ci_lo=None,
            mv78_student_hard_home_pair_ci_lo=math.nan,
            mv78_soft_minus_hard_ci_lo=None,
        )
        self.assertEqual(v_nan['placement_signal_verdict'], 'no_paragraph_placement_signal')
        self.assertEqual(v_nan['marks_placement_value_verdict'], 'marks_hurt_placement')
        self.assertEqual(v_nan['student_placement_transfer_verdict'], 'student_weak_or_fails_placement')


if __name__ == '__main__':
    unittest.main()
