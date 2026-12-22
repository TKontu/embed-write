"""Tests for MV-143 (D-177): Stage-1 hybrid BGE-M3 + frozen D-161 9-head role-and-mark
paragraph placement on Discovery CV and Public OOD-01.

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

from experiments import d177_mv143_hybrid_placement as mv143
from experiments import move_tagger_multi as mtm

ROLE_CLASSES = list(mv143.ROLE_CLASSES)
MARKS = list(mv143.MARKS)
N_ROLES = len(ROLE_CLASSES)
N_MARKS = len(MARKS)
BGE_DIM = 16  # small synthetic dim for fast unit tests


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
        doc_shift = rng.normal(0.0, 0.25, size=BGE_DIM)
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            paragraphs = []
            sent_cursor = 0
            # Orthogonal paragraph prototypes for BGE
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
                    # Include one disagreed sentence to confirm teacher-eligible filtering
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

                    # Role soft probabilities
                    if role_signal:
                        p_vec = np.full(N_ROLES, 0.05 / (N_ROLES - 1), dtype=np.float32)
                        p_vec[ROLE_CLASSES.index(role)] = 0.95
                    else:
                        p_vec = rng.dirichlet(np.ones(N_ROLES)).astype(np.float32)
                    role_probs_list.append(p_vec)

                    # Mark binary probabilities (shape (2,) = [1-p, p])
                    for m_idx, m_name in enumerate(MARKS):
                        if mark_signal:
                            p_yes = 0.92 if (m_idx % 3 == p_idx) else 0.08
                        else:
                            p_yes = float(rng.uniform(0.1, 0.9))
                        mark_probs_dict[m_name].append(np.array([1.0 - p_yes, p_yes], dtype=np.float32))

                    # BGE vector
                    if bge_signal:
                        v = para_protos[p_idx] + 0.15 * rng.normal(0.0, 1.0, size=BGE_DIM) + doc_shift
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
) -> tuple[mv143.At, dict[str, str]]:
    """Create a complete synthetic pinned-inputs workspace for MV-143."""
    disc_secs, disc_rows, disc_roles, disc_marks, disc_bge, _ = _make_synthetic_split(
        'disc', 10, with_folds=True, seed=101,
        role_signal=role_signal, mark_signal=mark_signal, bge_signal=bge_signal,
    )
    pub_prefix = 'disc' if overlap_disc_pub else 'pub'
    pub_secs, pub_rows, pub_roles, pub_marks, pub_bge, pub_sids = _make_synthetic_split(
        pub_prefix, 10, with_folds=False, seed=202,
        role_signal=role_signal, mark_signal=mark_signal, bge_signal=bge_signal,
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

    # MV-135 OOF predictions.npz: (3, cursor, 9) for role, (3, cursor, 2) for each mark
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

    # MV-141 predictions.npz: (N_pub, 9) for role, (N_pub, 2) for each mark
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

    # MV-92 vectors.npz: bge_m3_indep (N_disc, BGE_DIM)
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

    # Public OOD BGE vectors: ood_bge_vectors.npz (add extra unreferenced rows to mimic 13,015 superset)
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

    # MV-40 test_half & MV-33 freezes
    th_doc = 'disc_doc_00' if overlap_test_half else 'locked_test_half_doc_00'
    _write_json(mv40_dir / 'freeze.json', {
        'test': {'order': [{'section': [th_doc, 'sec_0']}]},
    })
    m33_doc = 'pub_doc_00' if overlap_mv33 else 'mv33_only_doc_00'
    _write_json(mv33_dir / 'freeze.json', {
        'sections': [{'key': [m33_doc, 'sec_0']}],
    })

    at_no_exp = mv143.At(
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
    )
    pinned = mv143._pinned_paths(at_no_exp)
    exp = {k: mtm._sha256_file(p) for k, p in pinned.items()}
    return at_no_exp._replace(expected_sha256=exp), exp


class TestMv143Verdicts(unittest.TestCase):
    """Exhaustive boundary tests for all 3 D-177 frozen verdict axes."""

    def test_marks_over_roles_verdict_boundaries(self) -> None:
        # Both splits home_pair > 0, no harm -> marks_improve_placement
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(0.01, 0.05), marks_disc_ia=(-0.01, 0.03),
            marks_pub_hp=(0.005, 0.04), marks_pub_ia=(-0.02, 0.02),
            hybrid_disc_hp=(-0.01, 0.02), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(-0.01, 0.02), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.75, bge_disc_ia_lo=0.75, bge_pub_hp_lo=0.75, bge_pub_ia_lo=0.75,
        )
        self.assertEqual(v['marks_over_roles_verdict'], 'marks_improve_placement')

        # Both splits intruder_auc > 0, no harm -> marks_improve_placement
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(-0.01, 0.02), marks_disc_ia=(0.01, 0.05),
            marks_pub_hp=(-0.01, 0.02), marks_pub_ia=(0.01, 0.05),
            hybrid_disc_hp=(-0.01, 0.02), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(-0.01, 0.02), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.75, bge_disc_ia_lo=0.75, bge_pub_hp_lo=0.75, bge_pub_ia_lo=0.75,
        )
        self.assertEqual(v['marks_over_roles_verdict'], 'marks_improve_placement')

        # Harm on one metric overrides gain on another -> marks_harm_placement
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(0.01, 0.05), marks_disc_ia=(-0.05, -0.001),
            marks_pub_hp=(0.01, 0.05), marks_pub_ia=(0.00, 0.02),
            hybrid_disc_hp=(-0.01, 0.02), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(-0.01, 0.02), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.75, bge_disc_ia_lo=0.75, bge_pub_hp_lo=0.75, bge_pub_ia_lo=0.75,
        )
        self.assertEqual(v['marks_over_roles_verdict'], 'marks_harm_placement')

        # Gain on only one split -> no_clear_mark_gain
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(0.01, 0.05), marks_disc_ia=(0.01, 0.05),
            marks_pub_hp=(-0.01, 0.02), marks_pub_ia=(-0.01, 0.02),
            hybrid_disc_hp=(-0.01, 0.02), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(-0.01, 0.02), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.75, bge_disc_ia_lo=0.75, bge_pub_hp_lo=0.75, bge_pub_ia_lo=0.75,
        )
        self.assertEqual(v['marks_over_roles_verdict'], 'no_clear_mark_gain')

    def test_hybrid_over_bge_verdict_boundaries(self) -> None:
        # All 4 ci_lo > 0 -> d161_improves_over_bge
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(-0.01, 0.01), marks_disc_ia=(-0.01, 0.01),
            marks_pub_hp=(-0.01, 0.01), marks_pub_ia=(-0.01, 0.01),
            hybrid_disc_hp=(0.001, 0.02), hybrid_disc_ia=(0.001, 0.02),
            hybrid_pub_hp=(0.001, 0.02), hybrid_pub_ia=(0.001, 0.02),
            bge_disc_hp_lo=0.60, bge_disc_ia_lo=0.60, bge_pub_hp_lo=0.60, bge_pub_ia_lo=0.60,
        )
        self.assertEqual(v['hybrid_over_bge_verdict'], 'd161_improves_over_bge')

        # Disc positive on 1 metric, no harm -> partial_hybrid_gain
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(-0.01, 0.01), marks_disc_ia=(-0.01, 0.01),
            marks_pub_hp=(-0.01, 0.01), marks_pub_ia=(-0.01, 0.01),
            hybrid_disc_hp=(0.002, 0.03), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(-0.01, 0.02), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.60, bge_disc_ia_lo=0.60, bge_pub_hp_lo=0.60, bge_pub_ia_lo=0.60,
        )
        self.assertEqual(v['hybrid_over_bge_verdict'], 'partial_hybrid_gain')

        # Disc positive but pub harmed -> hybrid_harms_bge
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(-0.01, 0.01), marks_disc_ia=(-0.01, 0.01),
            marks_pub_hp=(-0.01, 0.01), marks_pub_ia=(-0.01, 0.01),
            hybrid_disc_hp=(0.01, 0.03), hybrid_disc_ia=(0.01, 0.03),
            hybrid_pub_hp=(-0.04, -0.001), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.60, bge_disc_ia_lo=0.60, bge_pub_hp_lo=0.60, bge_pub_ia_lo=0.60,
        )
        self.assertEqual(v['hybrid_over_bge_verdict'], 'hybrid_harms_bge')

        # Nothing > 0 and no harm -> no_gain_over_bge
        v = mv143.evaluate_verdicts(
            marks_disc_hp=(-0.01, 0.01), marks_disc_ia=(-0.01, 0.01),
            marks_pub_hp=(-0.01, 0.01), marks_pub_ia=(-0.01, 0.01),
            hybrid_disc_hp=(-0.01, 0.02), hybrid_disc_ia=(-0.01, 0.02),
            hybrid_pub_hp=(0.01, 0.03), hybrid_pub_ia=(-0.01, 0.02),
            bge_disc_hp_lo=0.60, bge_disc_ia_lo=0.60, bge_pub_hp_lo=0.60, bge_pub_ia_lo=0.60,
        )
        self.assertEqual(v['hybrid_over_bge_verdict'], 'no_gain_over_bge')

    def test_bge_baseline_verdict_boundaries(self) -> None:
        base_kw = dict(
            marks_disc_hp=(-0.01, 0.01), marks_disc_ia=(-0.01, 0.01),
            marks_pub_hp=(-0.01, 0.01), marks_pub_ia=(-0.01, 0.01),
            hybrid_disc_hp=(-0.01, 0.01), hybrid_disc_ia=(-0.01, 0.01),
            hybrid_pub_hp=(-0.01, 0.01), hybrid_pub_ia=(-0.01, 0.01),
        )
        # All > 0.70 -> bge_strong_and_transfers
        v = mv143.evaluate_verdicts(
            **base_kw, bge_disc_hp_lo=0.701, bge_disc_ia_lo=0.701, bge_pub_hp_lo=0.701, bge_pub_ia_lo=0.701,
        )
        self.assertEqual(v['bge_baseline_verdict'], 'bge_strong_and_transfers')

        # Exactly 0.70 fails strict > 0.70 -> falls to bge_holds_and_transfers
        v = mv143.evaluate_verdicts(
            **base_kw, bge_disc_hp_lo=0.70, bge_disc_ia_lo=0.75, bge_pub_hp_lo=0.75, bge_pub_ia_lo=0.75,
        )
        self.assertEqual(v['bge_baseline_verdict'], 'bge_holds_and_transfers')

        # One <= 0.55 -> bge_not_shown
        v = mv143.evaluate_verdicts(
            **base_kw, bge_disc_hp_lo=0.55, bge_disc_ia_lo=0.80, bge_pub_hp_lo=0.80, bge_pub_ia_lo=0.80,
        )
        self.assertEqual(v['bge_baseline_verdict'], 'bge_not_shown')

        # Non-finite fails closed -> bge_not_shown
        v = mv143.evaluate_verdicts(
            **base_kw, bge_disc_hp_lo=math.nan, bge_disc_ia_lo=0.80, bge_pub_hp_lo=0.80, bge_pub_ia_lo=0.80,
        )
        self.assertEqual(v['bge_baseline_verdict'], 'bge_not_shown')


class TestMv143FreezeAndIsolation(unittest.TestCase):
    """Test Step 1 blind freeze, mutation detection, alignment, and isolation refusals."""

    def test_freeze_is_blind_never_calls_np_load_and_detects_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv143.freeze(at)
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

                vf = mv143.verify_freeze(at)
                self.assertTrue(vf['ok'])
                self.assertEqual(vf['freeze_sha256'], frz['freeze_sha256'])

            # Unexpected extra file triggers refusal
            extra = at.out / 'extra.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv143.verify_freeze(at)
            extra.unlink()

            # Mutated pinned input triggers refusal
            (at.mv135_dir / 'results.json').write_text('{"mutated": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv143.verify_freeze(at)

    def test_refuses_test_half_mv33_disc_pub_overlap_and_missing_bge(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub', 'drop_one_pub_bge'):
            with tempfile.TemporaryDirectory() as td:
                at, _ = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit, msg=f'expected refusal for {flag}'):
                    mv143.freeze(at)

    def test_run_refuses_without_valid_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with self.assertRaises(SystemExit):
                mv143.run(at, bootstrap_draws=50)


class TestMv143NoLeakageAndEndToEnd(unittest.TestCase):
    """Test strict training-fold-only w & z-score fitting, paired deltas, and synthetic Step 2."""

    def test_oof_hybrid_selection_has_zero_test_fold_leakage_and_tie_breaks_smaller_w(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv143.freeze(at)
            # Load synthetic records & build eligible sections
            disc_recs, pub_recs = mv143._load_all_records(at)
            disc_elig, _ = mv143._build_aligned_eligible(disc_recs)
            intruders = mv143._sample_intruders(disc_elig, seed=mv143.DISCOVERY_INTRUDER_SEED)

            # Fit fold 0 parameters on original data
            train_0 = [s for s in disc_elig if s[0][0] in {r['doc'] for r in disc_recs if r['fold'] != 0}]
            params_orig = mv143._fit_hybrid_params(
                train_0, intruders, primary_key='bge_only', secondary_key='roles_plus_marks',
            )

            # Mutate ALL vectors in fold 0 test docs arbitrarily -> fold 0 fitted params MUST NOT change
            fold0_docs = {r['doc'] for r in disc_recs if r['fold'] == 0}
            for (doc, _sec), paras in disc_elig:
                if doc in fold0_docs:
                    for recs in paras.values():
                        for r in recs:
                            r['vectors']['bge_only'] = np.zeros_like(r['vectors']['bge_only'])
                            r['vectors']['roles_plus_marks'] = np.zeros_like(r['vectors']['roles_plus_marks'])

            train_0_after = [s for s in disc_elig if s[0][0] not in fold0_docs]
            params_after = mv143._fit_hybrid_params(
                train_0_after, intruders, primary_key='bge_only', secondary_key='roles_plus_marks',
            )
            self.assertEqual(params_orig, params_after)

            # Tie-breaking test: when secondary_key == primary_key, all w give identical score -> w == 0.0
            for (_doc, _sec), paras in train_0:
                for recs in paras.values():
                    for r in recs:
                        r['vectors']['dup_bge'] = r['vectors']['bge_only'].copy()
            params_tie = mv143._fit_hybrid_params(
                train_0, intruders, primary_key='bge_only', secondary_key='dup_bge',
            )
            self.assertEqual(params_tie['w'], 0.0)

    def test_aligned_eligible_excludes_teacher_disagreed_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv143.freeze(at)
            disc_recs, pub_recs = mv143._load_all_records(at)
            _, disc_elig_keys = mv143._build_aligned_eligible(disc_recs)
            _, pub_elig_keys = mv143._build_aligned_eligible(pub_recs)
            # Planted teacher-disagreed sentence: d_idx=0, s_idx=0, p_idx=1, j=2 -> sentence index 6
            self.assertEqual(len(disc_elig_keys), 239)
            self.assertNotIn(('disc_doc_00', 'sec_0', 6), disc_elig_keys)
            self.assertEqual(len(pub_elig_keys), 239)
            self.assertNotIn(('pub_doc_00', 'sec_0', 6), pub_elig_keys)

    def test_synthetic_end_to_end_run_all_arms_paired_deltas_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td), role_signal=True, mark_signal=True, bge_signal=True)
            with mock.patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')):
                mv143.freeze(at)
                res = mv143.run(at, bootstrap_draws=80)
                vf2 = mv143.verify_freeze(at, allow_step2=True)
                self.assertTrue(vf2['ok'])
                self.assertEqual(vf2['files'], ['freeze.json', 'results.json'])

            self.assertTrue(res['provisional'])
            self.assertTrue(res['not_g05_pass'])
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            for split_name in ('discovery_cv', 'public_ood'):
                sp = res['splits'][split_name]
                self.assertEqual(sp['counts']['eligible_sentences'], 239)
                for arm in (
                    'roles_only', 'roles_plus_marks', 'marks_only',
                    'bge_only', 'bge_centered',
                    'hybrid_bge_plus_d161', 'hybrid_w05', 'hybrid_bge_plus_roles',
                    'roles_only_mv142_loo_ll',
                ):
                    self.assertIn(arm, sp['arms'])
                    hp = sp['arms'][arm]['home_pair_acc']['figure']
                    ia = sp['arms'][arm]['intruder_auc']['figure']
                    self.assertGreater(hp, 0.85, f'{split_name}/{arm} home_pair_acc too low')
                    self.assertGreater(ia, 0.85, f'{split_name}/{arm} intruder_auc too low')

                for delta_name in (
                    'roles_plus_marks_minus_roles_only',
                    'hybrid_bge_plus_d161_minus_bge_only',
                    'hybrid_bge_plus_d161_minus_roles_only',
                    'bge_only_minus_roles_only',
                ):
                    self.assertIn(delta_name, sp['paired_deltas'])
                    for metric in ('home_pair_acc', 'intruder_auc', 'home_top1_acc', 'intruder_top1'):
                        d_obj = sp['paired_deltas'][delta_name][metric]
                        self.assertTrue(math.isfinite(d_obj['figure']))
                        self.assertLessEqual(d_obj['ci_lo'], d_obj['ci_hi'] + 1e-12)

            self.assertEqual(res['verdicts']['bge_baseline_verdict'], 'bge_strong_and_transfers')
            self.assertIn(
                res['verdicts']['marks_over_roles_verdict'],
                ('marks_improve_placement', 'marks_harm_placement', 'no_clear_mark_gain'),
            )
            self.assertIn(
                res['verdicts']['hybrid_over_bge_verdict'],
                ('d161_improves_over_bge', 'partial_hybrid_gain', 'hybrid_harms_bge', 'no_gain_over_bge'),
            )


if __name__ == '__main__':
    unittest.main()
