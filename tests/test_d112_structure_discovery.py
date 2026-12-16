"""Tests for MV-83 Step 1: D-112 v3 Stage-1 Move Structure & Sequence Discovery (D-034)."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_structure_discovery as sd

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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def _build_synthetic_fixture(
    root: Path,
    *,
    mv75_seq_fn,
    mv82_seq_fn,
    student_mode: str = 'match',
    n_docs_mv75: int = 10,
    n_docs_mv82: int = 5,
    sections_per_doc_mv75: int = 2,
    sections_per_doc_mv82: int = 3,
    paras_per_sec: int = 2,
    sents_per_para: int = 6,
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
    out_dir = root / 'mv83'
    record_path = root / 'prereg.json'

    for d in (mv75_dir, mv76_dir, mv78_dir / 'run', mv82_dir, mv33_dir):
        d.mkdir(parents=True, exist_ok=True)

    role_to_idx = {r: i for i, r in enumerate(ROLES_9)}
    rng_fixture = np.random.default_rng(12345)

    # Build MV-75 sections & table (folds 0..4, 2 docs per fold by default)
    mv75_sections: list[dict] = []
    mv75_table: list[dict] = []
    fold_of_doc: dict[str, int] = {}
    mv76_oof_probs_list: list[np.ndarray] = []

    for d_idx in range(n_docs_mv75):
        doc = f'doc-{d_idx:02d}'
        fold = d_idx % 5
        fold_of_doc[doc] = fold
        for s_idx in range(sections_per_doc_mv75):
            sec = f's75-{s_idx}'
            paragraphs = []
            total_s = paras_per_sec * sents_per_para
            for p_idx in range(paras_per_sec):
                frame = [f'Synthetic sentence {d_idx} {s_idx} {p_idx} {k}.' for k in range(sents_per_para)]
                paragraphs.append({'text': ' '.join(frame), 'frame': frame})
            mv75_sections.append({
                'area': 'area-a',
                'doc': doc,
                'heading': f'Heading {s_idx}',
                'paragraphs': paragraphs,
                'section': sec,
                'use': 'main',
            })
            seq = mv75_seq_fn(d_idx, s_idx, total_s, paras_per_sec, sents_per_para)
            for sent_i in range(total_s):
                role_val = seq[sent_i]
                if role_val is None:
                    role_cell = {'A': ROLES_9[0], 'B': ROLES_9[1], 'soft': None}
                    p_vec = np.full(len(ROLES_9), 1.0 / len(ROLES_9), dtype=np.float64)
                else:
                    role_cell = {'A': role_val, 'B': role_val, 'soft': {role_val: 1.0}}
                    p_vec = np.full(len(ROLES_9), 0.01, dtype=np.float64)
                    p_vec[role_to_idx[role_val]] = 0.92
                    p_vec /= p_vec.sum()
                if label_sentinel is not None and sent_i == 0:
                    role_cell = {'A': label_sentinel, 'B': label_sentinel, 'soft': None}
                mv75_table.append({
                    'area': 'area-a',
                    'counts': True,
                    'doc': doc,
                    'fold': fold,
                    'marks': {},
                    'role': role_cell,
                    'section': sec,
                    'sentence': sent_i,
                    'top_up': [],
                    'use': 'main',
                })
                mv76_oof_probs_list.append(p_vec)

    # Build MV-82 sections & table (subset of docs, zero overlap with MV-75 unless inject_overlap)
    mv82_sections: list[dict] = []
    mv82_table: list[dict] = []
    mv82_student_probs_list: list[np.ndarray] = []
    mv78_fold_counts = {str(f): {'documents': 0, 'stretches': 0, 'sentences': 0} for f in range(5)}
    mv82_docs_by_fold: dict[int, set[str]] = {f: set() for f in range(5)}

    perm_map = list(range(len(ROLES_9)))
    rng_fixture.shuffle(perm_map)
    if perm_map == list(range(len(ROLES_9))):
        perm_map = perm_map[1:] + perm_map[:1]

    for d_idx in range(n_docs_mv82):
        doc = f'doc-{d_idx:02d}'
        fold = fold_of_doc[doc]
        stored_fold = (fold + 1) % 5 if (inject_fold_mismatch and d_idx == 0) else fold
        mv82_docs_by_fold[fold].add(doc)
        for s_idx in range(sections_per_doc_mv82):
            sec = 's75-0' if (inject_overlap and d_idx == 0 and s_idx == 0) else f's82-{s_idx}'
            paragraphs = []
            total_s = paras_per_sec * sents_per_para
            for p_idx in range(paras_per_sec):
                frame = [f'External synthetic sentence {d_idx} {s_idx} {p_idx} {k}.' for k in range(sents_per_para)]
                paragraphs.append({'text': ' '.join(frame), 'frame': frame})
            mv82_sections.append({
                'area': 'area-a',
                'doc': doc,
                'heading': f'Ext Heading {s_idx}',
                'paragraphs': paragraphs,
                'section': sec,
                'use': 'main',
            })
            seq = mv82_seq_fn(d_idx, s_idx, total_s, paras_per_sec, sents_per_para)
            for sent_i in range(total_s):
                role_val = seq[sent_i]
                agreed_role = role_val
                if label_sentinel is not None and sent_i == 0:
                    agreed_role = label_sentinel
                    role_cell = {'A': label_sentinel, 'B': label_sentinel}
                elif role_val is None:
                    role_cell = {'A': ROLES_9[0], 'B': ROLES_9[1]}
                else:
                    role_cell = {'A': role_val, 'B': role_val}
                mv82_table.append({
                    'agreed_marks': {},
                    'agreed_role': agreed_role,
                    'area': 'area-a',
                    'doc': doc,
                    'index': sent_i,
                    'marks': {},
                    'mv75_fold': stored_fold,
                    'role': role_cell,
                    'section': sec,
                    'sentence': sent_i,
                })
                # Student prediction vector
                base_idx = role_to_idx[role_val] if role_val in role_to_idx else 0
                if student_mode == 'match':
                    pred_idx = base_idx
                elif student_mode == 'permute':
                    pred_idx = int(rng_fixture.integers(0, len(ROLES_9)))
                else:
                    pred_idx = perm_map[base_idx]
                p_vec = np.full(len(ROLES_9), 0.01, dtype=np.float64)
                p_vec[pred_idx] = 0.92
                p_vec /= p_vec.sum()
                mv82_student_probs_list.append(p_vec)
            mv78_fold_counts[str(fold)]['stretches'] += 1
            mv78_fold_counts[str(fold)]['sentences'] += total_s

    for f in range(5):
        mv78_fold_counts[str(f)]['documents'] = len(mv82_docs_by_fold[f])

    # Write MV-75 files
    _write_jsonl(mv75_dir / 'sections_compat.jsonl', mv75_sections)
    _write_jsonl(mv75_dir / 'table_compat.jsonl', mv75_table)
    mv75_sec_sha = _sha256_file(mv75_dir / 'sections_compat.jsonl')
    mv75_tbl_sha = _sha256_file(mv75_dir / 'table_compat.jsonl')
    plan_obj = {
        'active_heads': ['role'],
        'arms': ['shared', 'only:role'],
        'folds': 5,
        'roles': list(ROLES_9),
        'marks': [],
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
    oof_arr = np.stack([np.asarray(mv76_oof_probs_list, dtype=np.float64)] * 3, axis=0)
    np.savez(mv76_dir / 'predictions.npz', shared__role=oof_arr)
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
    ext_arr = np.stack([np.asarray(mv82_student_probs_list, dtype=np.float64)] * 3, axis=0)
    np.savez(mv82_dir / 'mv76_predictions.npz', shared__role=ext_arr)
    mv82_npz_sha = _sha256_file(mv82_dir / 'mv76_predictions.npz')
    _write_json(mv82_dir / 'score_meta.json', {
        'complete': True,
        'freeze_sha256': mv82_frz_sha,
        'mv76_predictions_sha256': mv82_npz_sha,
        'n_eval_sentences': len(mv82_table),
    })
    _write_json(mv82_dir / 'eval_results.json', {'row': 'MV-82', 'complete': True})

    # Write MV-33 dir (for doc-overlap check)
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


class TestD112StructureDiscovery(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_and_label_inspection(self) -> None:
        """(a) freeze() & verify_freeze() succeed with np.load raising and never inspect/leak labels."""
        sentinel = 'SENTINEL_UNTOUCHED_LABEL_TOKEN_999'

        def _seq(_d: int, _s: int, total_s: int, _p: int, _sp: int) -> list[str]:
            return [ROLES_9[i % len(ROLES_9)] for i in range(total_s)]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_seq_fn=_seq,
                mv82_seq_fn=_seq,
                label_sentinel=sentinel,
            )
            with mock.patch('numpy.load', side_effect=AssertionError('np.load MUST NOT be called in Step 1')):
                res = sd.freeze(
                    mv75_dir=fx['mv75_dir'],
                    mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=fx['out_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=None,
                )
                vf = sd.verify_freeze(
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

    def test_stickiness_only_null_vs_cyclic_grammar(self) -> None:
        """(b) Stickiness-only null -> delta_bigram > 0 & delta_nonself <= 0; cyclic A->B->C -> delta_nonself > 0 & swap_acc > 0.8."""
        # 1. Stickiness-only null: P(stay) = 0.78, off-diagonal uniform across remaining 8 roles
        rng_null = np.random.default_rng(4242)

        def _sticky_seq(_d: int, _s: int, total_s: int, _p: int, _sp: int) -> list[str]:
            out = []
            cur = int(rng_null.integers(0, len(ROLES_9)))
            for _ in range(total_s):
                out.append(ROLES_9[cur])
                if rng_null.random() < 0.78:
                    continue
                others = [i for i in range(len(ROLES_9)) if i != cur]
                cur = int(others[int(rng_null.integers(0, len(others)))])
            return out

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_seq_fn=_sticky_seq,
                mv82_seq_fn=_sticky_seq,
                n_docs_mv75=15,
                n_docs_mv82=5,
                sections_per_doc_mv75=4,
                sections_per_doc_mv82=4,
                paras_per_sec=2,
                sents_per_para=12,
            )
            sd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res_null = sd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            self.assertGreater(res_null['mv75_cv']['delta_bigram']['figure'], 0.2)
            self.assertLessEqual(res_null['mv75_cv']['delta_nonself']['overall']['figure'], 0.02)
            self.assertLessEqual(res_null['mv75_cv']['delta_nonself']['overall']['ci_lo'], 0.01)
            self.assertEqual(res_null['verdicts']['structure_verdict'], 'stickiness_or_position_only')

        # 2. Cyclic grammar A -> B -> C -> A (with positional alignment)
        def _cyclic_seq(_d: int, _s: int, total_s: int, _p: int, _sp: int) -> list[str]:
            # Opening uses cycle 0->1->2, middle uses 3->4->5, closing uses 6->7->8
            out = []
            for i in range(total_s):
                pos = i / total_s
                if pos < 1.0 / 3.0:
                    out.append(ROLES_9[i % 3])
                elif pos < 2.0 / 3.0:
                    out.append(ROLES_9[3 + (i % 3)])
                else:
                    out.append(ROLES_9[6 + (i % 3)])
            return out

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_seq_fn=_cyclic_seq,
                mv82_seq_fn=_cyclic_seq,
                n_docs_mv75=10,
                n_docs_mv82=5,
                sections_per_doc_mv75=3,
                sections_per_doc_mv82=4,
                paras_per_sec=3,
                sents_per_para=6,
            )
            sd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res_cyc = sd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            self.assertGreater(res_cyc['mv75_cv']['delta_nonself']['overall']['figure'], 0.5)
            self.assertGreater(res_cyc['mv78_external']['delta_nonself']['overall']['figure'], 0.5)
            self.assertGreater(res_cyc['planted_swap']['teacher']['combined']['figure'], 0.8)
            self.assertEqual(res_cyc['verdicts']['structure_verdict'], 'order_beyond_stickiness_holds')

    def test_positional_only_signal(self) -> None:
        """(c) Positional-only synthetic test (opening/middle/closing) yields delta_pos > 0."""
        def _pos_seq(_d: int, _s: int, total_s: int, _p: int, _sp: int) -> list[str]:
            out = []
            for i in range(total_s):
                pos = i / total_s
                if pos < 1.0 / 3.0:
                    out.append(ROLES_9[0])
                elif pos < 2.0 / 3.0:
                    out.append(ROLES_9[1])
                else:
                    out.append(ROLES_9[2])
            return out

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_seq_fn=_pos_seq,
                mv82_seq_fn=_pos_seq,
                n_docs_mv75=10,
                n_docs_mv82=5,
                sections_per_doc_mv75=2,
                sections_per_doc_mv82=2,
                paras_per_sec=3,
                sents_per_para=3,
            )
            sd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            res = sd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            self.assertGreater(res['mv75_cv']['delta_pos']['figure'], 0.5)
            self.assertGreater(res['mv78_external']['delta_pos']['figure'], 0.5)
            self.assertGreater(res['mv75_cv']['delta_pos_para']['figure'], 0.5)

    def test_gap_breaking_and_paragraph_boundary_split(self) -> None:
        """(d) None/disagreed roles and non-consecutive indices break adjacency; within vs cross para split accurately."""
        # 2 paragraphs of 4 sentences each: indices 0,1,2,3 (para 0) and 4,5,6,7 (para 1)
        # Put None at index 1 (breaks 0-1 and 1-2) and omit index 6 from table (breaks 5-6 and 6-7)
        # Valid consecutive pairs should be: (2, 3) within-para, (3, 4) cross-para, (4, 5) within-para.
        def _seq(_d: int, _s: int, _total_s: int, _p: int, _sp: int) -> list[str | None]:
            return [ROLES_9[0], None, ROLES_9[1], ROLES_9[2], ROLES_9[3], ROLES_9[4], ROLES_9[5], ROLES_9[6]]

        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(
                Path(tmp),
                mv75_seq_fn=_seq,
                mv82_seq_fn=_seq,
                n_docs_mv75=5,
                n_docs_mv82=5,
                sections_per_doc_mv75=1,
                sections_per_doc_mv82=1,
                paras_per_sec=2,
                sents_per_para=4,
            )
            # Remove sentence 6 from mv82 table_compat.jsonl and update mv78 freeze sentence counts
            tbl82_path = fx['mv82_dir'] / 'table_compat.jsonl'
            rows82 = [json.loads(line) for line in tbl82_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            rows82 = [r for r in rows82 if r['sentence'] != 6]
            _write_jsonl(tbl82_path, rows82)
            frz78_path = fx['mv78_dir'] / 'freeze.json'
            frz78 = json.loads(frz78_path.read_text(encoding='utf-8'))
            for f_str in frz78['mv75_folds']:
                frz78['mv75_folds'][f_str]['sentences'] -= 1
            _write_json(frz78_path, frz78)
            # Slice mv82 mv76_predictions.npz to match len(rows82)
            with np.load(fx['mv82_dir'] / 'mv76_predictions.npz') as npz:
                arr = npz['shared__role']
            keep_mask = [i % 8 != 6 for i in range(arr.shape[1])]
            np.savez(fx['mv82_dir'] / 'mv76_predictions.npz', shared__role=arr[:, keep_mask, :])
            sm82 = json.loads((fx['mv82_dir'] / 'score_meta.json').read_text(encoding='utf-8'))
            sm82['mv76_predictions_sha256'] = _sha256_file(fx['mv82_dir'] / 'mv76_predictions.npz')
            sm82['n_eval_sentences'] = len(rows82)
            _write_json(fx['mv82_dir'] / 'score_meta.json', sm82)

            frz_res = sd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            # In mv82, each of 5 sections has indices [0,1,2,3,4,5,7] -> raw adj pairs per sec = 5:
            # (0,1),(1,2),(2,3) same-para, (3,4) cross-para, (4,5) same-para => 4 same, 1 cross per sec
            sc82 = frz_res['structural_counts']['mv82']
            self.assertEqual(sc82['raw_adj_pairs'], 25)
            self.assertEqual(sc82['raw_same_para_pairs'], 20)
            self.assertEqual(sc82['raw_cross_para_pairs'], 5)

            res = sd.run(
                out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=100,
            )
            # Valid agreed pairs per section in mv82: (2,3) same, (3,4) cross, (4,5) same => 15 total, 10 same, 5 cross
            ext = res['mv78_external']
            self.assertEqual(ext['counts']['valid_pairs'], 15)
            self.assertEqual(ext['counts']['valid_nonself_pairs'], 15)
            self.assertEqual(ext['counts']['valid_nonself_within_para'], 10)
            self.assertEqual(ext['counts']['valid_nonself_cross_para'], 5)

    def test_fold_isolation_zero_leakage(self) -> None:
        """(e) Held-out fold k doc labels never enter fold k's fitted model counts."""
        def _build_records(flip_fold0: bool) -> list[dict]:
            recs = []
            for fold in range(5):
                doc = f'doc-{fold}'
                roles = (
                    [ROLES_9[7], ROLES_9[8], ROLES_9[7], ROLES_9[8]]
                    if (fold == 0 and flip_fold0)
                    else [ROLES_9[0], ROLES_9[1], ROLES_9[2], ROLES_9[0]]
                )
                for i, r in enumerate(roles):
                    recs.append({
                        'doc': doc,
                        'section': 's0',
                        'fold': fold,
                        'sentence': i,
                        'para_idx': i // 2,
                        'is_para_start': (i % 2 == 0),
                        'total_frame_sentences': 4,
                        'third': sd.assign_third(i, 4),
                        'role': r,
                    })
            return recs

        m_a = sd.fit_fold_model([r for r in _build_records(False) if r['fold'] != 0], ROLES_9)
        m_b = sd.fit_fold_model([r for r in _build_records(True) if r['fold'] != 0], ROLES_9)
        np.testing.assert_array_equal(m_a['unigram_counts'], m_b['unigram_counts'])
        np.testing.assert_array_equal(m_a['bigram_counts'], m_b['bigram_counts'])
        np.testing.assert_array_equal(m_a['pos_counts'], m_b['pos_counts'])

    def test_student_structure_transfer_match_vs_permuted(self) -> None:
        """(f) Matching predictions yield high Pearson/Spearman r/rho; permuted yield low/negative."""
        rng_seq = np.random.default_rng(7777)

        def _seq(_d: int, _s: int, total_s: int, _p: int, _sp: int) -> list[str]:
            out = []
            for i in range(total_s):
                pos = i / total_s
                if pos < 1.0 / 3.0:
                    base = i % 3
                elif pos < 2.0 / 3.0:
                    base = 3 + (i % 3)
                else:
                    base = 6 + (i % 3)
                # 75% follow structured cycle, 25% random role so >=10 cells qualify with varied log-lifts
                if rng_seq.random() < 0.75:
                    out.append(ROLES_9[base])
                else:
                    out.append(ROLES_9[int(rng_seq.integers(0, len(ROLES_9)))])
            return out

        with tempfile.TemporaryDirectory() as tmp_match, tempfile.TemporaryDirectory() as tmp_perm:
            fx_m = _build_synthetic_fixture(
                Path(tmp_match), mv75_seq_fn=_seq, mv82_seq_fn=_seq, student_mode='match',
                n_docs_mv75=10, n_docs_mv82=5, sections_per_doc_mv75=4, sections_per_doc_mv82=6,
                paras_per_sec=3, sents_per_para=10,
            )
            sd.freeze(
                mv75_dir=fx_m['mv75_dir'], mv76_dir=fx_m['mv76_dir'], mv78_dir=fx_m['mv78_dir'],
                mv82_dir=fx_m['mv82_dir'], mv33_dir=fx_m['mv33_dir'], out=fx_m['out_dir'],
                record_path=fx_m['record_path'], expected_sha256=None,
            )
            res_m = sd.run(
                out=fx_m['out_dir'], mv75_dir=fx_m['mv75_dir'], mv76_dir=fx_m['mv76_dir'],
                mv78_dir=fx_m['mv78_dir'], mv82_dir=fx_m['mv82_dir'], mv33_dir=fx_m['mv33_dir'],
                record_path=fx_m['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            st_m = res_m['student_transfer']
            self.assertGreater(st_m['transition_correlation']['pearson_r'], 0.99)
            self.assertGreater(st_m['transition_correlation']['spearman_rho'], 0.99)
            self.assertGreater(st_m['position_correlation']['pearson_r'], 0.99)
            self.assertGreater(st_m['position_correlation']['spearman_rho'], 0.99)
            self.assertEqual(res_m['verdicts']['student_structure_transfer'], 'student_preserves_structure')

            fx_p = _build_synthetic_fixture(
                Path(tmp_perm), mv75_seq_fn=_seq, mv82_seq_fn=_seq, student_mode='permute',
                n_docs_mv75=10, n_docs_mv82=5, sections_per_doc_mv75=4, sections_per_doc_mv82=6,
                paras_per_sec=3, sents_per_para=10,
            )
            sd.freeze(
                mv75_dir=fx_p['mv75_dir'], mv76_dir=fx_p['mv76_dir'], mv78_dir=fx_p['mv78_dir'],
                mv82_dir=fx_p['mv82_dir'], mv33_dir=fx_p['mv33_dir'], out=fx_p['out_dir'],
                record_path=fx_p['record_path'], expected_sha256=None,
            )
            res_p = sd.run(
                out=fx_p['out_dir'], mv75_dir=fx_p['mv75_dir'], mv76_dir=fx_p['mv76_dir'],
                mv78_dir=fx_p['mv78_dir'], mv82_dir=fx_p['mv82_dir'], mv33_dir=fx_p['mv33_dir'],
                record_path=fx_p['record_path'], expected_sha256=None, bootstrap_draws=200,
            )
            st_p = res_p['student_transfer']
            self.assertLess(st_p['transition_correlation']['pearson_r'], 0.50)
            self.assertLess(st_p['transition_correlation']['spearman_rho'], 0.50)
            self.assertLess(st_p['position_correlation']['pearson_r'], 0.50)
            self.assertEqual(res_p['verdicts']['student_structure_transfer'], 'student_loses_structure')

    def test_negative_tamper_overlap_and_fold_mismatch_refusals(self) -> None:
        """(g) Refuses SHA-256 tamper, sentence overlap, MV-33 doc overlap, and fold mismatch."""
        def _seq(_d: int, _s: int, total_s: int, _p: int, _sp: int) -> list[str]:
            return [ROLES_9[i % len(ROLES_9)] for i in range(total_s)]

        # 1. Sentence overlap refusal
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_seq_fn=_seq, mv82_seq_fn=_seq, inject_overlap=True)
            with self.assertRaises(SystemExit):
                sd.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        # 2. Fold mismatch refusal
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_seq_fn=_seq, mv82_seq_fn=_seq, inject_fold_mismatch=True)
            with self.assertRaises(SystemExit):
                sd.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        # 3. MV-33 doc overlap refusal
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_seq_fn=_seq, mv82_seq_fn=_seq, inject_mv33_overlap=True)
            with self.assertRaises(SystemExit):
                sd.freeze(
                    mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                    mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )

        # 4. Post-freeze SHA-256 tamper refusal in verify_freeze and run
        with tempfile.TemporaryDirectory() as tmp:
            fx = _build_synthetic_fixture(Path(tmp), mv75_seq_fn=_seq, mv82_seq_fn=_seq)
            sd.freeze(
                mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'], mv78_dir=fx['mv78_dir'],
                mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'], out=fx['out_dir'],
                record_path=fx['record_path'], expected_sha256=None,
            )
            # Tamper with mv82 eval_results.json
            (fx['mv82_dir'] / 'eval_results.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                sd.verify_freeze(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'], expected_sha256=None,
                )
            with self.assertRaises(SystemExit):
                sd.run(
                    out=fx['out_dir'], mv75_dir=fx['mv75_dir'], mv76_dir=fx['mv76_dir'],
                    mv78_dir=fx['mv78_dir'], mv82_dir=fx['mv82_dir'], mv33_dir=fx['mv33_dir'],
                    record_path=fx['record_path'], expected_sha256=None, bootstrap_draws=50,
                )

    def test_evaluate_verdicts_exhaustive_and_boundaries(self) -> None:
        """(h) Exhaustive coverage of every branch & boundary value of evaluate_verdicts."""
        # Structure verdict: order_beyond_stickiness_holds (ext_nonself_ci_lo > 0)
        v = sd.evaluate_verdicts(
            cv_delta_bigram_ci_lo=0.10,
            cv_delta_nonself_ci_lo=0.011,
            cv_delta_pos_ci_lo=0.011,
            ext_delta_nonself=0.05,
            ext_delta_nonself_ci_lo=0.001,
            ext_delta_pos=0.04,
            ext_delta_pos_ci_lo=-0.01,
            transition_pearson_r=0.70,
            position_pearson_r=0.80,
            student_ext_delta_bigram=0.10,
            student_ext_delta_bigram_ci_lo=0.001,
        )
        self.assertEqual(v['structure_verdict'], 'order_beyond_stickiness_holds')
        self.assertEqual(v['student_structure_transfer'], 'student_preserves_structure')

        # Structure verdict: order_beyond_stickiness_holds (via ext_pos_ci_lo > 0)
        v = sd.evaluate_verdicts(
            cv_delta_bigram_ci_lo=0.10,
            cv_delta_nonself_ci_lo=0.02,
            cv_delta_pos_ci_lo=0.02,
            ext_delta_nonself=0.01,
            ext_delta_nonself_ci_lo=-0.01,
            ext_delta_pos=0.04,
            ext_delta_pos_ci_lo=0.001,
            transition_pearson_r=0.6999,
            position_pearson_r=0.85,
            student_ext_delta_bigram=0.05,
            student_ext_delta_bigram_ci_lo=0.01,
        )
        self.assertEqual(v['structure_verdict'], 'order_beyond_stickiness_holds')
        self.assertEqual(v['student_structure_transfer'], 'partial_student_transfer')

        # Boundary: cv_delta_nonself_ci_lo == 0.01 (strict > 0.01 fails) -> stickiness_or_position_only
        v = sd.evaluate_verdicts(
            cv_delta_bigram_ci_lo=0.05,
            cv_delta_nonself_ci_lo=0.01,
            cv_delta_pos_ci_lo=0.02,
            ext_delta_nonself=0.05,
            ext_delta_nonself_ci_lo=0.02,
            ext_delta_pos=0.05,
            ext_delta_pos_ci_lo=0.02,
            transition_pearson_r=0.50,
            position_pearson_r=0.40,
            student_ext_delta_bigram=0.01,
            student_ext_delta_bigram_ci_lo=-0.01,
        )
        self.assertEqual(v['structure_verdict'], 'stickiness_or_position_only')
        self.assertEqual(v['student_structure_transfer'], 'partial_student_transfer')

        # Boundary: student_ext_delta_bigram_ci_lo == 0.0 (strict > 0.0 fails) -> partial_student_transfer
        v = sd.evaluate_verdicts(
            cv_delta_bigram_ci_lo=0.01,
            cv_delta_nonself_ci_lo=0.0,
            cv_delta_pos_ci_lo=0.01,
            ext_delta_nonself=0.0,
            ext_delta_nonself_ci_lo=-0.01,
            ext_delta_pos=0.0,
            ext_delta_pos_ci_lo=-0.01,
            transition_pearson_r=0.80,
            position_pearson_r=0.90,
            student_ext_delta_bigram=0.05,
            student_ext_delta_bigram_ci_lo=0.0,
        )
        self.assertEqual(v['structure_verdict'], 'no_held_out_structure_detected')
        self.assertEqual(v['student_structure_transfer'], 'partial_student_transfer')

        # student_loses_structure: r < 0.50 and pos < 0.60, or student_ext_delta_bigram <= 0.0, or None/NaN
        v = sd.evaluate_verdicts(
            cv_delta_bigram_ci_lo=None,
            cv_delta_nonself_ci_lo=math.nan,
            cv_delta_pos_ci_lo=None,
            ext_delta_nonself=None,
            ext_delta_nonself_ci_lo=None,
            ext_delta_pos=None,
            ext_delta_pos_ci_lo=None,
            transition_pearson_r=0.80,
            position_pearson_r=0.90,
            student_ext_delta_bigram=0.0,
            student_ext_delta_bigram_ci_lo=0.0,
        )
        self.assertEqual(v['structure_verdict'], 'no_held_out_structure_detected')
        self.assertEqual(v['student_structure_transfer'], 'student_loses_structure')


if __name__ == '__main__':
    unittest.main()
