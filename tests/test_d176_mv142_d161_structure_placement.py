"""Tests for MV-142 (D-176): Stage-1 move structure, sequence, and paragraph-placement verification.

Strictly synthetic in-memory/tempdir fixtures ONLY: zero reads of real corpus, private outputs,
or network sockets (LLAMASWAP_URL blocked).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d176_mv142_d161_structure_placement as mv142
from experiments import move_tagger_multi as mtm

ROLE_CLASSES = list(mv142.ROLE_CLASSES)
N_ROLES = len(ROLE_CLASSES)


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


def _make_role_cell(a: str | None, b: str | None) -> dict:
    if a is not None and b is not None:
        if a == b:
            return {'A': a, 'B': b, 'soft': {a: 1.0}}
        return {'A': a, 'B': b, 'soft': {a: 0.5, b: 0.5}}
    return {'A': a, 'B': b, 'soft': None}


def _make_synthetic_split(
    prefix: str,
    n_docs: int,
    *,
    with_folds: bool,
    seed: int,
    structured: bool = True,
) -> tuple[list[dict], list[dict], np.ndarray]:
    """Build synthetic sections, table rows, and soft student probs for a split.

    Each doc has 2 sections; each section has 3 paragraphs of 4 sentences (12 sents/section).
    When structured=True:
      - Para 0 (opening): roles cycle deterministically R0 -> R1 -> R0 -> R1
      - Para 1 (middle): roles cycle deterministically R2 -> R3 -> R2 -> R3
      - Para 2 (closing): roles cycle deterministically R4 -> R5 -> R4 -> R5
    This guarantees strong non-self transition structure, strong positional structure,
    strong paragraph cohesion, and strong cross-paragraph misplacement recovery.
    """
    rng = np.random.default_rng(seed)
    sections: list[dict] = []
    table_rows: list[dict] = []
    probs_list: list[np.ndarray] = []

    para_patterns = [
        [ROLE_CLASSES[0], ROLE_CLASSES[1], ROLE_CLASSES[0], ROLE_CLASSES[1]],
        [ROLE_CLASSES[2], ROLE_CLASSES[3], ROLE_CLASSES[2], ROLE_CLASSES[3]],
        [ROLE_CLASSES[4], ROLE_CLASSES[5], ROLE_CLASSES[4], ROLE_CLASSES[5]],
    ]

    for d_idx in range(n_docs):
        doc_id = f'{prefix}_doc_{d_idx:02d}'
        fold = (d_idx % 5) if with_folds else None
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            paragraphs = []
            sent_cursor = 0
            for p_idx in range(3):
                frame = [f'Synthetic sentence {doc_id} {sec_id} p{p_idx} s{j}.' for j in range(4)]
                paragraphs.append({'frame': frame})
                for j in range(4):
                    if structured:
                        role = para_patterns[p_idx][j]
                    else:
                        role = ROLE_CLASSES[int(rng.integers(0, N_ROLES))]
                    # Make one sentence disagreed occasionally to test non-bridging
                    if d_idx == 0 and s_idx == 0 and p_idx == 1 and j == 2:
                        cell = _make_role_cell(ROLE_CLASSES[0], ROLE_CLASSES[1])
                    else:
                        cell = _make_role_cell(role, role)

                    row = {
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': sent_cursor,
                        'fold': fold,
                        'use': 'main',
                        'counts': with_folds,
                        'role': cell,
                        'marks': {},
                    }
                    if not with_folds:
                        row['training'] = 'never'
                    table_rows.append(row)

                    # Soft student probability vector peaked on true role
                    p_vec = np.full(N_ROLES, 0.02 / (N_ROLES - 1), dtype=np.float32)
                    p_vec[ROLE_CLASSES.index(role)] = 0.98
                    probs_list.append(p_vec)
                    sent_cursor += 1
            sections.append({'doc': doc_id, 'section': sec_id, 'paragraphs': paragraphs})

    probs = np.stack(probs_list, axis=0)
    return sections, table_rows, probs


def _build_synthetic_workspace(
    root: Path,
    *,
    overlap_test_half: bool = False,
    overlap_mv33: bool = False,
    overlap_disc_pub: bool = False,
    structured: bool = True,
) -> tuple[mv142.At, dict[str, str]]:
    """Create a complete synthetic pinned-inputs workspace for MV-142."""
    disc_secs, disc_rows, disc_probs = _make_synthetic_split(
        'disc', 10, with_folds=True, seed=101, structured=structured,
    )
    pub_prefix = 'disc' if overlap_disc_pub else 'pub'
    pub_secs, pub_rows, pub_probs = _make_synthetic_split(
        pub_prefix, 10, with_folds=False, seed=202, structured=structured,
    )

    mv134_dir = root / 'mv134'
    mv135_dir = root / 'mv135'
    mv141_dir = root / 'mv141'
    mv84_dir = root / 'mv84'
    ood_dir = root / 'ood01'
    mv40_dir = root / 'mv40'
    mv33_dir = root / 'mv33'
    out_dir = root / 'out'

    _write_jsonl(mv134_dir / 'table-discovery.jsonl', disc_rows)
    _write_jsonl(mv134_dir / 'table-public.jsonl', pub_rows)
    _write_jsonl(mv84_dir / 'sections_compat.jsonl', disc_secs)
    _write_jsonl(ood_dir / 'sections.jsonl', pub_secs)

    # Build mv84/plan.json matching disc_secs
    plan_sections = []
    cursor = 0
    for sec in disc_secs:
        n_s = sum(len(p['frame']) for p in sec['paragraphs'])
        plan_sections.append({
            'doc': sec['doc'],
            'section': sec['section'],
            'start': cursor,
            'sentences': n_s,
        })
        cursor += n_s
    _write_json(mv84_dir / 'plan.json', {
        'roles': ROLE_CLASSES,
        'folds': 5,
        'sections': plan_sections,
    })

    # Build mv135/score/predictions.npz with shape (3, total_plan_sents, 9)
    (mv135_dir / 'score').mkdir(parents=True, exist_ok=True)
    priv_role_3 = np.stack([disc_probs, disc_probs, disc_probs], axis=0)
    np.savez_compressed(mv135_dir / 'score' / 'predictions.npz', private__role=priv_role_3)
    pub_keys_sha = mtm._sha256_obj([[r['doc'], r['section'], r['sentence']] for r in pub_rows])
    _write_json(mv135_dir / 'score' / 'score.json', {
        'row': 'MV-135',
        'private_sentences': cursor,
        'public_sentences': len(pub_rows),
        'public_keys_sha256': pub_keys_sha,
        'predictions_sha256': mtm._sha256_file(mv135_dir / 'score' / 'predictions.npz'),
        'labels': {
            'sha256': {
                'table-discovery.jsonl': mtm._sha256_file(mv134_dir / 'table-discovery.jsonl'),
                'table-public.jsonl': mtm._sha256_file(mv134_dir / 'table-public.jsonl'),
            },
        },
    })
    _write_json(mv135_dir / 'results.json', {'row': 'MV-135', 'ok': True})

    # Build mv141/predictions.npz with shape (len(pub_rows), 9)
    mv141_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mv141_dir / 'predictions.npz', role=pub_probs)
    _write_json(mv141_dir / 'score_meta.json', {
        'row': 'MV-141',
        'predictions_sha256': mtm._sha256_file(mv141_dir / 'predictions.npz'),
        'public_keys_sha256': pub_keys_sha,
        'n_sentences': len(pub_rows),
        'n_documents': len({r['doc'] for r in pub_rows}),
    })
    _write_json(mv141_dir / 'results.json', {'row': 'MV-141', 'verdict': 'no_collapse_detected'})

    # Build mv40/freeze.json (test_half) and mv33/freeze.json
    test_half_docs = [f'th_doc_{i:02d}' for i in range(5)]
    if overlap_test_half:
        test_half_docs[0] = 'disc_doc_00'
    _write_json(mv40_dir / 'freeze.json', {
        'test': {'order': [{'section': [d, 'sec_0']} for d in test_half_docs]},
    })

    mv33_docs = [f'mv33_doc_{i:02d}' for i in range(4)]
    if overlap_mv33:
        mv33_docs[0] = 'pub_doc_00'
    _write_json(mv33_dir / 'freeze.json', {
        'sections': [{'key': [d, 'sec_0']} for d in mv33_docs],
    })

    at = mv142.At(
        out=out_dir,
        mv134_dir=mv134_dir,
        mv135_dir=mv135_dir,
        mv141_dir=mv141_dir,
        mv84_dir=mv84_dir,
        ood_dir=ood_dir,
        mv40_freeze=mv40_dir / 'freeze.json',
        mv33_freeze=mv33_dir / 'freeze.json',
        expected_sha256=None,
    )
    return at, {'pub_keys_sha': pub_keys_sha}


class TestMV142Verdicts(unittest.TestCase):
    """Exhaustive boundary tests for all 3 D-176 verdict axes."""

    def test_structure_verdict_boundaries(self) -> None:
        # 1. order_beyond_stickiness_holds
        v = mv142.evaluate_verdicts(
            disc_delta_bigram_ci_lo=0.10,
            disc_delta_nonself_ci_lo=0.001,
            disc_delta_pos_ci_lo=0.001,
            pub_delta_bigram_ci_lo=0.10,
            pub_delta_nonself_ci_lo=0.001,
            pub_delta_pos_ci_lo=0.001,
            disc_teacher_home_pair_ci_lo=0.40,
            disc_teacher_intruder_ci_lo=0.40,
            disc_student_home_pair_ci_lo=0.40,
            disc_student_intruder_ci_lo=0.40,
            pub_teacher_home_pair_ci_lo=0.40,
            pub_teacher_intruder_ci_lo=0.40,
            pub_student_home_pair_ci_lo=0.40,
            pub_student_intruder_ci_lo=0.40,
            disc_trans_r=0.50,
            disc_pos_r=0.50,
            pub_trans_r=0.50,
            pub_pos_r=0.50,
        )
        self.assertEqual(v['structure_verdict'], 'order_beyond_stickiness_holds')

        # 2. Boundary: exactly 0.0 does NOT satisfy > 0.0 -> falls back to stickiness_or_position_only
        v2 = mv142.evaluate_verdicts(
            disc_delta_bigram_ci_lo=0.05,
            disc_delta_nonself_ci_lo=0.0,
            disc_delta_pos_ci_lo=0.02,
            pub_delta_bigram_ci_lo=0.05,
            pub_delta_nonself_ci_lo=0.02,
            pub_delta_pos_ci_lo=0.02,
            disc_teacher_home_pair_ci_lo=0.40,
            disc_teacher_intruder_ci_lo=0.40,
            disc_student_home_pair_ci_lo=0.40,
            disc_student_intruder_ci_lo=0.40,
            pub_teacher_home_pair_ci_lo=0.40,
            pub_teacher_intruder_ci_lo=0.40,
            pub_student_home_pair_ci_lo=0.40,
            pub_student_intruder_ci_lo=0.40,
            disc_trans_r=0.50,
            disc_pos_r=0.50,
            pub_trans_r=0.50,
            pub_pos_r=0.50,
        )
        self.assertEqual(v2['structure_verdict'], 'stickiness_or_position_only')

        # 3. no_held_out_structure_detected (including None/NaN)
        v3 = mv142.evaluate_verdicts(
            disc_delta_bigram_ci_lo=0.0,
            disc_delta_nonself_ci_lo=-0.01,
            disc_delta_pos_ci_lo=float('nan'),
            pub_delta_bigram_ci_lo=None,
            pub_delta_nonself_ci_lo=-0.02,
            pub_delta_pos_ci_lo=-0.01,
            disc_teacher_home_pair_ci_lo=0.40,
            disc_teacher_intruder_ci_lo=0.40,
            disc_student_home_pair_ci_lo=0.40,
            disc_student_intruder_ci_lo=0.40,
            pub_teacher_home_pair_ci_lo=0.40,
            pub_teacher_intruder_ci_lo=0.40,
            pub_student_home_pair_ci_lo=0.40,
            pub_student_intruder_ci_lo=0.40,
            disc_trans_r=None,
            disc_pos_r=None,
            pub_trans_r=None,
            pub_pos_r=None,
        )
        self.assertEqual(v3['structure_verdict'], 'no_held_out_structure_detected')

    def test_placement_verdict_boundaries(self) -> None:
        base = dict(
            disc_delta_bigram_ci_lo=0.0,
            disc_delta_nonself_ci_lo=0.0,
            disc_delta_pos_ci_lo=0.0,
            pub_delta_bigram_ci_lo=0.0,
            pub_delta_nonself_ci_lo=0.0,
            pub_delta_pos_ci_lo=0.0,
            disc_trans_r=0.50,
            disc_pos_r=0.50,
            pub_trans_r=0.50,
            pub_pos_r=0.50,
        )
        # 1. placement_holds_and_transfers
        v1 = mv142.evaluate_verdicts(
            **base,
            disc_teacher_home_pair_ci_lo=0.56,
            disc_teacher_intruder_ci_lo=0.56,
            disc_student_home_pair_ci_lo=0.56,
            disc_student_intruder_ci_lo=0.56,
            pub_teacher_home_pair_ci_lo=0.56,
            pub_teacher_intruder_ci_lo=0.56,
            pub_student_home_pair_ci_lo=0.56,
            pub_student_intruder_ci_lo=0.56,
        )
        self.assertEqual(v1['placement_verdict'], 'placement_holds_and_transfers')

        # 2. Boundary: student public intruder == 0.55 (not > 0.55) -> teacher_only_or_partial
        v2 = mv142.evaluate_verdicts(
            **base,
            disc_teacher_home_pair_ci_lo=0.60,
            disc_teacher_intruder_ci_lo=0.60,
            disc_student_home_pair_ci_lo=0.60,
            disc_student_intruder_ci_lo=0.60,
            pub_teacher_home_pair_ci_lo=0.60,
            pub_teacher_intruder_ci_lo=0.60,
            pub_student_home_pair_ci_lo=0.60,
            pub_student_intruder_ci_lo=0.55,
        )
        self.assertEqual(v2['placement_verdict'], 'teacher_only_or_partial')

        # 3. placement_not_shown
        v3 = mv142.evaluate_verdicts(
            **base,
            disc_teacher_home_pair_ci_lo=0.55,
            disc_teacher_intruder_ci_lo=0.60,
            disc_student_home_pair_ci_lo=0.50,
            disc_student_intruder_ci_lo=0.50,
            pub_teacher_home_pair_ci_lo=0.50,
            pub_teacher_intruder_ci_lo=0.50,
            pub_student_home_pair_ci_lo=0.50,
            pub_student_intruder_ci_lo=0.50,
        )
        self.assertEqual(v3['placement_verdict'], 'placement_not_shown')

    def test_student_transfer_verdict_boundaries(self) -> None:
        base = dict(
            disc_delta_bigram_ci_lo=0.0,
            disc_delta_nonself_ci_lo=0.0,
            disc_delta_pos_ci_lo=0.0,
            pub_delta_bigram_ci_lo=0.0,
            pub_delta_nonself_ci_lo=0.0,
            pub_delta_pos_ci_lo=0.0,
            disc_teacher_home_pair_ci_lo=0.50,
            disc_teacher_intruder_ci_lo=0.50,
            disc_student_home_pair_ci_lo=0.50,
            disc_student_intruder_ci_lo=0.50,
            pub_teacher_home_pair_ci_lo=0.50,
            pub_teacher_intruder_ci_lo=0.50,
            pub_student_home_pair_ci_lo=0.50,
            pub_student_intruder_ci_lo=0.50,
        )
        # 1. student_preserves_structure (exact boundary >= 0.85 and >= 0.90)
        v1 = mv142.evaluate_verdicts(
            **base, disc_trans_r=0.85, disc_pos_r=0.90, pub_trans_r=0.85, pub_pos_r=0.90,
        )
        self.assertEqual(v1['student_structure_transfer'], 'student_preserves_structure')

        # 2. partial_student_transfer (pub_pos_r < 0.90 but >= 0.70)
        v2 = mv142.evaluate_verdicts(
            **base, disc_trans_r=0.85, disc_pos_r=0.90, pub_trans_r=0.85, pub_pos_r=0.899,
        )
        self.assertEqual(v2['student_structure_transfer'], 'partial_student_transfer')

        # 3. student_loses_structure (all < 0.70)
        v3 = mv142.evaluate_verdicts(
            **base, disc_trans_r=0.699, disc_pos_r=0.699, pub_trans_r=0.699, pub_pos_r=0.699,
        )
        self.assertEqual(v3['student_structure_transfer'], 'student_loses_structure')


class TestMV142MathAndBlindFreeze(unittest.TestCase):
    """Test Part A/B math, non-self vs stickiness separation, freeze/verify-freeze, and isolation."""

    def test_stickiness_vs_nonself_separation(self) -> None:
        # Pure sticky runs (R0,R0,R0,R0, R1,R1,R1,R1, ...) with random next-run choice
        # should show high delta_bigram but ~0 delta_nonself.
        rng = np.random.default_rng(12345)
        records = []
        for d in range(10):
            fold = d % 5
            seq = []
            cur = int(rng.integers(0, N_ROLES))
            for _ in range(10):
                seq.extend([cur] * 4)
                others = [r for r in range(N_ROLES) if r != cur]
                cur = others[int(rng.integers(0, len(others)))]
            tot = len(seq)
            for idx, ri in enumerate(seq):
                records.append({
                    'row_idx': idx,
                    'doc': f'd{d}',
                    'section': 's0',
                    'fold': fold,
                    'sentence': idx,
                    'para_idx': idx // 4,
                    'is_para_start': (idx % 4 == 0),
                    'total_frame_sentences': tot,
                    'third': mv142.sd.assign_third(idx, tot),
                    'role': ROLE_CLASSES[ri],
                })
        models = {
            k: mv142.sd.fit_fold_model([r for r in records if r['fold'] != k], ROLE_CLASSES)
            for k in range(5)
        }
        ev = mv142.sd.evaluate_records(records, models, ROLE_CLASSES, bootstrap_draws=100, bootstrap_seed=7)
        self.assertGreater(ev['delta_bigram']['ci_lo'], 0.5)
        self.assertLess(ev['delta_nonself']['overall']['figure'], 0.05)

    def test_role_cohesion_js_and_cosine_math(self) -> None:
        # Identical role vectors within paragraph, orthogonal across paragraphs -> delta_cohesion == 1.0
        q0 = np.zeros(N_ROLES, dtype=np.float64)
        q0[0] = 1.0
        q1 = np.zeros(N_ROLES, dtype=np.float64)
        q1[1] = 1.0
        paras = {
            0: [
                {'doc': 'd0', 'section': 's0', 'sentence': 0, 'para_idx': 0, 'role_vec': q0, 'hard_role_idx': 0},
                {'doc': 'd0', 'section': 's0', 'sentence': 1, 'para_idx': 0, 'role_vec': q0, 'hard_role_idx': 0},
            ],
            1: [
                {'doc': 'd0', 'section': 's0', 'sentence': 2, 'para_idx': 1, 'role_vec': q1, 'hard_role_idx': 1},
                {'doc': 'd0', 'section': 's0', 'sentence': 3, 'para_idx': 1, 'role_vec': q1, 'hard_role_idx': 1},
            ],
        }
        coh = mv142.evaluate_role_cohesion(
            [(('d0', 's0'), paras)], ['d0'], bootstrap_draws=50, bootstrap_seed=42,
        )
        self.assertAlmostEqual(coh['delta_cohesion_cosine']['figure'], 1.0, places=6)
        self.assertAlmostEqual(coh['delta_cohesion_js']['figure'], 1.0, places=6)

    def test_freeze_verify_and_run_end_to_end_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td), structured=True)

            # Block np.load during freeze and verify_freeze to enforce strict Step 1 blindness
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz_res = mv142.freeze(at)
                self.assertTrue(frz_res['ok'])
                self.assertEqual(frz_res['files'], ['freeze.json'])
                self.assertEqual(frz_res['isolation']['test_half_overlap'], 0)
                self.assertEqual(frz_res['isolation']['mv33_overlap'], 0)
                self.assertEqual(frz_res['isolation']['discovery_public_overlap'], 0)

                vf_res = mv142.verify_freeze(at)
                self.assertTrue(vf_res['ok'])
                self.assertEqual(vf_res['files'], ['freeze.json'])

            # Unexpected file in out dir must fail verify_freeze
            extra = at.out / 'extra.txt'
            extra.write_text('unexpected', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv142.verify_freeze(at)
            extra.unlink()

            # Mutating an input file must fail verify_freeze
            orig_bytes = (at.mv135_dir / 'results.json').read_bytes()
            (at.mv135_dir / 'results.json').write_text('{"mutated": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv142.verify_freeze(at)
            (at.mv135_dir / 'results.json').write_bytes(orig_bytes)

            # Run on structured synthetic data -> all 3 verdicts should hold strongly
            run_res = mv142.run(at, bootstrap_draws=100)
            self.assertEqual(run_res['verdicts']['structure_verdict'], 'order_beyond_stickiness_holds')
            self.assertEqual(run_res['verdicts']['placement_verdict'], 'placement_holds_and_transfers')
            self.assertEqual(run_res['verdicts']['student_structure_transfer'], 'student_preserves_structure')

            # verify_freeze with allow_step2=True succeeds after run, while allow_step2=False refuses
            with self.assertRaises(SystemExit):
                mv142.verify_freeze(at, allow_step2=False)
            vf2 = mv142.verify_freeze(at, allow_step2=True)
            self.assertTrue(vf2['ok'])
            self.assertEqual(vf2['files'], ['freeze.json', 'results.json'])

            # Running a second time refuses (results.json already exists)
            with self.assertRaises(SystemExit):
                mv142.run(at, bootstrap_draws=50)

    def test_isolation_refuses_test_half_mv33_and_disc_pub_overlap(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub'):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as td:
                at, _ = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit):
                    mv142.freeze(at)

    def test_no_network_calls_during_freeze_or_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td), structured=True)
            with mock.patch.object(socket, 'create_connection', side_effect=AssertionError('network forbidden')):
                mv142.freeze(at)
                mv142.verify_freeze(at)
                mv142.run(at, bootstrap_draws=50)


if __name__ == '__main__':
    unittest.main()
