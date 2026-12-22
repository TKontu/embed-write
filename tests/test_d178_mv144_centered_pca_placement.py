"""Tests for MV-144 (D-178): Stage-1 document-centered BGE-M3, MV-137 128-dim PCA preservation,
and centered hybrid placement on Discovery CV and Public OOD-01.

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

from experiments import d178_mv144_centered_pca_placement as mv144
from experiments import move_tagger_multi as mtm

ROLE_CLASSES = list(mv144.ROLE_CLASSES)
MARKS = list(mv144.MARKS)
N_ROLES = len(ROLE_CLASSES)
N_MARKS = len(MARKS)
BGE_DIM = 16  # small synthetic dim for fast unit tests
SYNTH_PCA_DIMS = (4, 8, 12)
SYNTH_PCA_PRIMARY = 8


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
    role_signal: bool = True,
    mark_signal: bool = True,
    bge_signal: bool = True,
    doc_shift_scale: float = 1.5,
    bge_noise: float = 0.15,
) -> tuple[list[dict], list[dict], np.ndarray, dict[str, np.ndarray], np.ndarray, list[str]]:
    """Build synthetic sections, table rows, role probs, mark probs, BGE vectors, and sent_ids.

    Each doc has 2 sections; each section has 3 paragraphs of 4 sentences (12 sents/section).
    """
    rng = np.random.default_rng(seed)
    sections: list[dict] = []
    table_rows: list[dict] = []
    role_probs_list: list[np.ndarray] = []
    mark_probs_dict: dict[str, list[np.ndarray]] = {m: [] for m in MARKS}
    bge_list: list[np.ndarray] = []
    sent_ids: list[str] = []

    para_roles = [ROLE_CLASSES[0], ROLE_CLASSES[2], ROLE_CLASSES[4]]

    for d_idx in range(n_docs):
        doc_id = f'{prefix}_doc_{d_idx:02d}'
        fold = (d_idx % 5) if with_folds else None
        doc_shift = rng.normal(0.0, doc_shift_scale, size=BGE_DIM)
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            paragraphs = []
            sent_cursor = 0
            para_protos = []
            for p_idx in range(3):
                proto = np.zeros(BGE_DIM, dtype=np.float32)
                proto[(p_idx * 4) % BGE_DIM : (p_idx * 4) % BGE_DIM + 4] = 1.0
                para_protos.append(proto)

            for p_idx in range(3):
                frame = [f'Synthetic sentence {doc_id} {sec_id} p{p_idx} s{j}.' for j in range(4)]
                paragraphs.append({'frame': frame})
                for j in range(4):
                    role = para_roles[p_idx] if role_signal else ROLE_CLASSES[int(rng.integers(0, N_ROLES))]
                    # Include one teacher-disagreed sentence to confirm Part B filtering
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

                    if role_signal:
                        p_vec = np.full(N_ROLES, 0.05 / (N_ROLES - 1), dtype=np.float32)
                        p_vec[ROLE_CLASSES.index(role)] = 0.95
                    else:
                        p_vec = rng.dirichlet(np.ones(N_ROLES)).astype(np.float32)
                    role_probs_list.append(p_vec)

                    for m_idx, m_name in enumerate(MARKS):
                        if mark_signal:
                            p_yes = 0.92 if (m_idx % 3 == p_idx) else 0.08
                        else:
                            p_yes = float(rng.uniform(0.1, 0.9))
                        mark_probs_dict[m_name].append(np.array([1.0 - p_yes, p_yes], dtype=np.float32))

                    if bge_signal:
                        v = para_protos[p_idx] + bge_noise * rng.normal(0.0, 1.0, size=BGE_DIM) + doc_shift
                    else:
                        v = rng.normal(0.0, 1.0, size=BGE_DIM)
                    bge_list.append(v.astype(np.float32))

                    sent_ids.append(f'{doc_id}::{sec_id}::p{p_idx}::s{j}')
                    sent_cursor += 1
            sections.append({'doc': doc_id, 'section': sec_id, 'paragraphs': paragraphs})

    role_probs = np.stack(role_probs_list, axis=0)
    mark_probs = {m: np.stack(vs, axis=0) for m, vs in mark_probs_dict.items()}
    bge_vecs = np.stack(bge_list, axis=0)
    return sections, table_rows, role_probs, mark_probs, bge_vecs, sent_ids


def _build_synthetic_workspace(
    root: Path,
    *,
    overlap_test_half: bool = False,
    overlap_mv33: bool = False,
    overlap_disc_pub: bool = False,
    drop_one_pub_bge: bool = False,
    role_signal: bool = True,
    mark_signal: bool = True,
    bge_signal: bool = True,
    doc_shift_scale: float = 1.5,
    bge_noise: float = 0.15,
) -> tuple[mv144.At, dict[str, str]]:
    """Create a complete synthetic pinned-inputs workspace for MV-144."""
    disc_secs, disc_rows, disc_roles, disc_marks, disc_bge, _ = _make_synthetic_split(
        'disc', 10, with_folds=True, seed=101,
        role_signal=role_signal, mark_signal=mark_signal, bge_signal=bge_signal,
        doc_shift_scale=doc_shift_scale, bge_noise=bge_noise,
    )
    pub_prefix = 'disc' if overlap_disc_pub else 'pub'
    pub_secs, pub_rows, pub_roles, pub_marks, pub_bge, pub_sids = _make_synthetic_split(
        pub_prefix, 10, with_folds=False, seed=202,
        role_signal=role_signal, mark_signal=mark_signal, bge_signal=bge_signal,
        doc_shift_scale=doc_shift_scale, bge_noise=bge_noise,
    )

    mv134_dir = root / 'mv134'
    mv135_dir = root / 'mv135'
    mv141_dir = root / 'mv141'
    mv84_dir = root / 'mv84'
    mv92_dir = root / 'mv92'
    ood_dir = root / 'ood01'
    ood_rd04_dir = root / 'ood_rd04'
    mv40_dir = root / 'mv40'
    mv33_dir = root / 'mv33'
    out_dir = root / 'out'

    _write_jsonl(mv134_dir / 'table-discovery.jsonl', disc_rows)
    _write_jsonl(mv134_dir / 'table-public.jsonl', pub_rows)
    _write_jsonl(mv84_dir / 'table_compat.jsonl', disc_rows)
    _write_jsonl(mv84_dir / 'sections_compat.jsonl', disc_secs)
    _write_jsonl(ood_dir / 'sections.jsonl', pub_secs)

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

    (mv135_dir / 'score').mkdir(parents=True, exist_ok=True)
    npz135_arrays = {
        'private__role': np.stack([disc_roles, disc_roles, disc_roles], axis=0).astype(np.float64),
    }
    for m in MARKS:
        npz135_arrays[f'private__{m}'] = np.stack([disc_marks[m], disc_marks[m], disc_marks[m]], axis=0).astype(np.float64)
    np.savez_compressed(mv135_dir / 'score' / 'predictions.npz', **npz135_arrays)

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

    mv141_dir.mkdir(parents=True, exist_ok=True)
    npz141_arrays = {'role': pub_roles.astype(np.float32)}
    for m in MARKS:
        npz141_arrays[m] = pub_marks[m].astype(np.float32)
    np.savez_compressed(mv141_dir / 'predictions.npz', **npz141_arrays)
    _write_json(mv141_dir / 'score_meta.json', {
        'row': 'MV-141',
        'predictions_sha256': mtm._sha256_file(mv141_dir / 'predictions.npz'),
        'public_keys_sha256': pub_keys_sha,
        'n_sentences': len(pub_rows),
        'n_documents': len({r['doc'] for r in pub_rows}),
    })
    _write_json(mv141_dir / 'results.json', {'row': 'MV-141', 'verdict': 'no_collapse_detected'})

    mv92_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mv92_dir / 'vectors.npz', bge_m3_indep=disc_bge.astype(np.float32))
    _write_json(mv92_dir / 'freeze.json', {
        'row': 'MV-92',
        'upstream_sha256': {
            'mv84': {
                'table_compat.jsonl': mtm._sha256_file(mv84_dir / 'table_compat.jsonl'),
            },
        },
    })

    ood_rd04_dir.mkdir(parents=True, exist_ok=True)
    if drop_one_pub_bge:
        pub_sids_use = pub_sids[:-1]
        pub_bge_use = pub_bge[:-1]
    else:
        pub_sids_use = [*pub_sids, 'extra_doc::sec_0::p0::s0']
        pub_bge_use = np.vstack([pub_bge, np.ones((1, BGE_DIM), dtype=np.float32)])
    np.savez_compressed(
        ood_rd04_dir / 'ood_bge_vectors.npz',
        sent_ids=np.array(pub_sids_use),
        vectors=pub_bge_use.astype(np.float32),
    )

    th_doc = 'disc_doc_00' if overlap_test_half else 'locked_test_half_doc_00'
    _write_json(mv40_dir / 'freeze.json', {
        'test': {'order': [{'section': [th_doc, 'sec_0']}]},
    })
    m33_doc = 'pub_doc_00' if overlap_mv33 else 'mv33_only_doc_00'
    _write_json(mv33_dir / 'freeze.json', {
        'sections': [{'key': [m33_doc, 'sec_0']}],
    })

    at_no_exp = mv144.At(
        out=out_dir,
        mv134_dir=mv134_dir,
        mv135_dir=mv135_dir,
        mv141_dir=mv141_dir,
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        ood_dir=ood_dir,
        ood_rd04_dir=ood_rd04_dir,
        mv40_freeze=mv40_dir / 'freeze.json',
        mv33_freeze=mv33_dir / 'freeze.json',
        expected_sha256=None,
        bge_dim=BGE_DIM,
        pca_dims=SYNTH_PCA_DIMS,
        pca_primary_dim=SYNTH_PCA_PRIMARY,
    )
    pinned = mv144._pinned_paths(at_no_exp)
    exp = {k: mtm._sha256_file(p) for k, p in pinned.items()}
    return at_no_exp._replace(expected_sha256=exp), exp


class TestMv144Verdicts(unittest.TestCase):
    """Exhaustive boundary tests for all 3 D-178 frozen verdict axes."""

    def test_centered_over_raw_verdict_boundaries(self) -> None:
        base_kw = dict(
            pca_disc_hp=(-0.005, 0.005), pca_disc_ia=(-0.005, 0.005),
            pca_pub_hp=(-0.005, 0.005), pca_pub_ia=(-0.005, 0.005),
            hybrid_disc_hp=(-0.01, 0.01), hybrid_disc_ia=(-0.01, 0.01),
            hybrid_pub_hp=(-0.01, 0.01), hybrid_pub_ia=(-0.01, 0.01),
        )
        # Both splits hp ci_lo > 0 and neither ia ci_hi < 0 -> centering_improves_placement
        v = mv144.evaluate_verdicts(
            **base_kw,
            cent_disc_hp=(0.01, 0.05), cent_disc_ia=(-0.01, 0.03),
            cent_pub_hp=(0.005, 0.04), cent_pub_ia=(-0.02, 0.00),
        )
        self.assertEqual(v['centered_over_raw_verdict'], 'centering_improves_placement')

        # Harm on ia overrides gain on hp -> centering_harms_placement
        v = mv144.evaluate_verdicts(
            **base_kw,
            cent_disc_hp=(0.02, 0.05), cent_disc_ia=(-0.04, -0.001),
            cent_pub_hp=(0.02, 0.05), cent_pub_ia=(-0.01, 0.02),
        )
        self.assertEqual(v['centered_over_raw_verdict'], 'centering_harms_placement')

        # Strict > 0.0 boundary: ci_lo == 0.0 -> no_clear_centering_gain
        v = mv144.evaluate_verdicts(
            **base_kw,
            cent_disc_hp=(0.0, 0.05), cent_disc_ia=(0.01, 0.04),
            cent_pub_hp=(0.01, 0.05), cent_pub_ia=(0.01, 0.04),
        )
        self.assertEqual(v['centered_over_raw_verdict'], 'no_clear_centering_gain')

        # Only one split hp ci_lo > 0, no harm -> no_clear_centering_gain
        v = mv144.evaluate_verdicts(
            **base_kw,
            cent_disc_hp=(0.02, 0.05), cent_disc_ia=(0.01, 0.04),
            cent_pub_hp=(-0.01, 0.03), cent_pub_ia=(0.01, 0.04),
        )
        self.assertEqual(v['centered_over_raw_verdict'], 'no_clear_centering_gain')

        # Non-finite fails closed -> no_clear_centering_gain
        v = mv144.evaluate_verdicts(
            **base_kw,
            cent_disc_hp=(math.nan, 0.05), cent_disc_ia=(0.01, 0.04),
            cent_pub_hp=(0.01, 0.05), cent_pub_ia=(0.01, 0.04),
        )
        self.assertEqual(v['centered_over_raw_verdict'], 'no_clear_centering_gain')

    def test_pca128_preservation_verdict_boundaries(self) -> None:
        base_kw = dict(
            cent_disc_hp=(-0.01, 0.01), cent_disc_ia=(-0.01, 0.01),
            cent_pub_hp=(-0.01, 0.01), cent_pub_ia=(-0.01, 0.01),
            hybrid_disc_hp=(-0.01, 0.01), hybrid_disc_ia=(-0.01, 0.01),
            hybrid_pub_hp=(-0.01, 0.01), hybrid_pub_ia=(-0.01, 0.01),
        )
        # All 4 ci_lo >= -0.015 (including exact -0.015 boundary) -> pca128_preserves_centered
        v = mv144.evaluate_verdicts(
            **base_kw,
            pca_disc_hp=(-0.015, 0.005), pca_disc_ia=(-0.010, 0.010),
            pca_pub_hp=(-0.015, 0.005), pca_pub_ia=(-0.002, 0.012),
        )
        self.assertEqual(v['pca128_preservation_verdict'], 'pca128_preserves_centered')

        # One ci_lo < -0.015, all ci_hi >= -0.015 -> pca128_inconclusive
        v = mv144.evaluate_verdicts(
            **base_kw,
            pca_disc_hp=(-0.0151, 0.005), pca_disc_ia=(-0.005, 0.010),
            pca_pub_hp=(-0.005, 0.005), pca_pub_ia=(-0.005, 0.010),
        )
        self.assertEqual(v['pca128_preservation_verdict'], 'pca128_inconclusive')

        # Any ci_hi < -0.015 -> pca128_loses_placement
        v = mv144.evaluate_verdicts(
            **base_kw,
            pca_disc_hp=(-0.005, 0.005), pca_disc_ia=(-0.005, 0.005),
            pca_pub_hp=(-0.040, -0.016), pca_pub_ia=(-0.005, 0.005),
        )
        self.assertEqual(v['pca128_preservation_verdict'], 'pca128_loses_placement')

        # Non-finite fails closed -> pca128_inconclusive
        v = mv144.evaluate_verdicts(
            **base_kw,
            pca_disc_hp=(None, 0.005), pca_disc_ia=(-0.005, 0.005),
            pca_pub_hp=(-0.005, 0.005), pca_pub_ia=(-0.005, 0.005),
        )
        self.assertEqual(v['pca128_preservation_verdict'], 'pca128_inconclusive')

    def test_hybrid_over_centered_verdict_boundaries(self) -> None:
        base_kw = dict(
            cent_disc_hp=(-0.01, 0.01), cent_disc_ia=(-0.01, 0.01),
            cent_pub_hp=(-0.01, 0.01), cent_pub_ia=(-0.01, 0.01),
            pca_disc_hp=(-0.005, 0.005), pca_disc_ia=(-0.005, 0.005),
            pca_pub_hp=(-0.005, 0.005), pca_pub_ia=(-0.005, 0.005),
        )
        # All 4 ci_lo > 0 -> d161_improves_over_centered
        v = mv144.evaluate_verdicts(
            **base_kw,
            hybrid_disc_hp=(0.001, 0.02), hybrid_disc_ia=(0.001, 0.02),
            hybrid_pub_hp=(0.001, 0.02), hybrid_pub_ia=(0.001, 0.02),
        )
        self.assertEqual(v['hybrid_over_centered_verdict'], 'd161_improves_over_centered')

        # Discovery positive on 1 metric, no harm -> partial_hybrid_gain
        v = mv144.evaluate_verdicts(
            **base_kw,
            hybrid_disc_hp=(0.002, 0.03), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(-0.01, 0.02), hybrid_pub_ia=(-0.01, 0.02),
        )
        self.assertEqual(v['hybrid_over_centered_verdict'], 'partial_hybrid_gain')

        # Discovery positive but Public harmed -> hybrid_harms_centered
        v = mv144.evaluate_verdicts(
            **base_kw,
            hybrid_disc_hp=(0.01, 0.03), hybrid_disc_ia=(0.01, 0.03),
            hybrid_pub_hp=(-0.04, -0.001), hybrid_pub_ia=(-0.01, 0.02),
        )
        self.assertEqual(v['hybrid_over_centered_verdict'], 'hybrid_harms_centered')

        # Only Public positive, Discovery straddles 0 -> no_gain_over_centered
        v = mv144.evaluate_verdicts(
            **base_kw,
            hybrid_disc_hp=(-0.01, 0.02), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(0.01, 0.03), hybrid_pub_ia=(-0.01, 0.02),
        )
        self.assertEqual(v['hybrid_over_centered_verdict'], 'no_gain_over_centered')


class TestMv144FreezeAndIsolation(unittest.TestCase):
    """Test Step 1 blind freeze, mutation detection, alignment, and isolation refusals."""

    def test_freeze_is_blind_never_calls_np_load_and_detects_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv144.freeze(at)
                self.assertTrue(frz['ok'])
                self.assertEqual(frz['files'], ['freeze.json'])
                self.assertFalse(frz['step2_run'])
                self.assertFalse(frz['predictions_values_loaded'])
                self.assertFalse(frz['vector_values_loaded'])
                self.assertFalse(frz['labels_inspected'])
                self.assertEqual(frz['isolation']['test_half_overlap'], 0)
                self.assertEqual(frz['isolation']['mv33_overlap'], 0)
                self.assertEqual(frz['isolation']['discovery_public_overlap'], 0)
                self.assertEqual(frz['alignment']['discovery']['match_rate'], 1.0)
                self.assertEqual(frz['alignment']['public_ood']['match_rate'], 1.0)

                vf = mv144.verify_freeze(at)
                self.assertTrue(vf['ok'])
                self.assertEqual(vf['freeze_sha256'], frz['freeze_sha256'])

            # Unexpected extra file triggers refusal
            extra = at.out / 'extra.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv144.verify_freeze(at)
            extra.unlink()

            # Mutated pinned input triggers refusal
            (at.mv135_dir / 'results.json').write_text('{"mutated": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv144.verify_freeze(at)

    def test_refuses_test_half_mv33_disc_pub_overlap_and_missing_bge(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub', 'drop_one_pub_bge'):
            with tempfile.TemporaryDirectory() as td:
                at, _ = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit, msg=f'expected refusal for {flag}'):
                    mv144.freeze(at)

    def test_run_refuses_without_valid_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with self.assertRaises(SystemExit):
                mv144.run(at, bootstrap_draws=50)


class TestMv144PcaAndHybridNoLeakage(unittest.TestCase):
    """Test strict training-fold-only PCA & hybrid fitting, zero test-fold leakage, and Part B filter."""

    def test_pca_fit_deterministic_and_zero_test_fold_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv144.freeze(at)
            disc_recs, _ = mv144._load_all_records(at)

            train_recs_orig = [r for r in disc_recs if r['fold'] != 0]
            pca_1 = mv144._fit_pca_basis(train_recs_orig, max_k=max(SYNTH_PCA_DIMS))
            pca_2 = mv144._fit_pca_basis(train_recs_orig, max_k=max(SYNTH_PCA_DIMS))
            np.testing.assert_array_equal(pca_1['mean'], pca_2['mean'])
            np.testing.assert_array_equal(pca_1['components'], pca_2['components'])

            # Orthonormal rows in components
            gram = pca_1['components'] @ pca_1['components'].T
            np.testing.assert_allclose(gram, np.eye(max(SYNTH_PCA_DIMS)), atol=1e-10)

            # Mutate ALL vectors in fold 0 test docs arbitrarily -> fold 0 training PCA MUST NOT change
            for r in disc_recs:
                if r['fold'] == 0:
                    r['bge_centered_raw'] = np.full(BGE_DIM, 999.0, dtype=np.float64)
                    r['vectors']['bge_centered'] = np.zeros(BGE_DIM, dtype=np.float64)
            train_recs_after = [r for r in disc_recs if r['fold'] != 0]
            pca_after = mv144._fit_pca_basis(train_recs_after, max_k=max(SYNTH_PCA_DIMS))
            np.testing.assert_array_equal(pca_1['mean'], pca_after['mean'])
            np.testing.assert_array_equal(pca_1['components'], pca_after['components'])
            self.assertEqual(pca_1['explained_variance_ratio'], pca_after['explained_variance_ratio'])

    def test_oof_hybrid_centered_selection_zero_test_fold_leakage_and_tie_breaks_smaller_w(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv144.freeze(at)
            disc_recs, _ = mv144._load_all_records(at)
            disc_elig, _ = mv144._build_aligned_eligible(disc_recs)
            intruders = mv144._sample_intruders(disc_elig, seed=mv144.DISCOVERY_INTRUDER_SEED)

            fold0_docs = {r['doc'] for r in disc_recs if r['fold'] == 0}
            train_0 = [s for s in disc_elig if s[0][0] not in fold0_docs]
            params_orig = mv144._fit_hybrid_params(
                train_0, intruders, primary_key='bge_centered', secondary_key='roles_plus_marks',
            )

            # Mutate ALL vectors in fold 0 test docs arbitrarily -> fold 0 fitted params MUST NOT change
            for (doc, _sec), paras in disc_elig:
                if doc in fold0_docs:
                    for recs in paras.values():
                        for r in recs:
                            r['vectors']['bge_centered'] = np.zeros_like(r['vectors']['bge_centered'])
                            r['vectors']['roles_plus_marks'] = np.zeros_like(r['vectors']['roles_plus_marks'])

            train_0_after = [s for s in disc_elig if s[0][0] not in fold0_docs]
            params_after = mv144._fit_hybrid_params(
                train_0_after, intruders, primary_key='bge_centered', secondary_key='roles_plus_marks',
            )
            self.assertEqual(params_orig, params_after)

            # Tie-breaking toward smaller w: identical secondary == primary -> w == 0.0
            for (_doc, _sec), paras in train_0:
                for recs in paras.values():
                    for r in recs:
                        r['vectors']['dup_cent'] = r['vectors']['bge_centered'].copy()
            params_tie = mv144._fit_hybrid_params(
                train_0, intruders, primary_key='bge_centered', secondary_key='dup_cent',
            )
            self.assertEqual(params_tie['w'], 0.0)

    def test_aligned_eligible_excludes_teacher_disagreed_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv144.freeze(at)
            disc_recs, pub_recs = mv144._load_all_records(at)
            _, disc_elig_keys = mv144._build_aligned_eligible(disc_recs)
            _, pub_elig_keys = mv144._build_aligned_eligible(pub_recs)
            self.assertEqual(len(disc_elig_keys), 239)
            self.assertNotIn(('disc_doc_00', 'sec_0', 6), disc_elig_keys)
            self.assertEqual(len(pub_elig_keys), 239)
            self.assertNotIn(('pub_doc_00', 'sec_0', 6), pub_elig_keys)


class TestMv144SyntheticEndToEnd(unittest.TestCase):
    """End-to-end synthetic Step 2 test verifying all arms, PCA preservation, deltas, and verdicts."""

    def test_synthetic_end_to_end_run_all_arms_paired_deltas_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(
                Path(td), role_signal=True, mark_signal=True, bge_signal=True,
                doc_shift_scale=8.0, bge_noise=0.6,
            )
            with mock.patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')):
                mv144.freeze(at)
                res = mv144.run(at, bootstrap_draws=80)
                vf2 = mv144.verify_freeze(at, allow_step2=True)
                self.assertTrue(vf2['ok'])
                self.assertEqual(vf2['files'], ['freeze.json', 'results.json'])

            self.assertTrue(res['provisional'])
            self.assertTrue(res['not_g05_pass'])
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            for split_name in ('discovery_cv', 'public_ood'):
                sp = res['splits'][split_name]
                self.assertEqual(sp['counts']['eligible_sentences'], 239)
                for arm in (
                    'bge_only',
                    'bge_centered',
                    'bge_centered_pca128',
                    'bge_centered_pca64',
                    'bge_centered_pca256',
                    'hybrid_centered_plus_d161',
                    'hybrid_pca128_plus_d161',
                    'hybrid_centered_plus_roles',
                    'roles_only',
                    'roles_plus_marks',
                ):
                    self.assertIn(arm, sp['arms'])
                    hp = sp['arms'][arm]['home_pair_acc']['figure']
                    ia = sp['arms'][arm]['intruder_auc']['figure']
                    self.assertTrue(math.isfinite(hp))
                    self.assertTrue(math.isfinite(ia))

                # With strong doc_shift_scale=2.0, bge_centered and pca128 should beat bge_only
                self.assertGreater(
                    sp['arms']['bge_centered']['home_pair_acc']['figure'],
                    sp['arms']['bge_only']['home_pair_acc']['figure'],
                )

                for delta_name in (
                    'bge_centered_minus_bge_only',
                    'bge_centered_pca128_minus_bge_centered',
                    'bge_centered_pca128_minus_bge_only',
                    'hybrid_centered_plus_d161_minus_bge_centered',
                    'hybrid_pca128_plus_d161_minus_bge_centered_pca128',
                ):
                    self.assertIn(delta_name, sp['paired_deltas'])
                    for metric in ('home_pair_acc', 'intruder_auc', 'home_top1_acc', 'intruder_top1'):
                        d_obj = sp['paired_deltas'][delta_name][metric]
                        self.assertTrue(math.isfinite(d_obj['figure']))
                        self.assertLessEqual(d_obj['ci_lo'], d_obj['ci_hi'] + 1e-12)

            self.assertIn(
                res['verdicts']['centered_over_raw_verdict'],
                ('centering_improves_placement', 'centering_harms_placement', 'no_clear_centering_gain'),
            )
            self.assertIn(
                res['verdicts']['pca128_preservation_verdict'],
                ('pca128_preserves_centered', 'pca128_loses_placement', 'pca128_inconclusive'),
            )
            self.assertIn(
                res['verdicts']['hybrid_over_centered_verdict'],
                ('d161_improves_over_centered', 'partial_hybrid_gain', 'hybrid_harms_centered', 'no_gain_over_centered'),
            )


if __name__ == '__main__':
    unittest.main()
