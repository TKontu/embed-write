"""Tests for MV-145 (D-179): Stage-1 operational G-05 cross-paragraph misplacement flagging
and two-layer funnel recall on Discovery CV and Public OOD-01.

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

from experiments import d179_mv145_operational_placement_flagging as mv145
from experiments import move_tagger_multi as mtm

ROLE_CLASSES = list(mv145.ROLE_CLASSES)
MARKS = list(mv145.MARKS)
N_ROLES = len(ROLE_CLASSES)
N_MARKS = len(MARKS)
BGE_DIM = 16
SYNTH_PCA_DIMS = (4, 8, 12)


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
) -> tuple[mv145.At, dict[str, str]]:
    """Create a complete synthetic pinned-inputs workspace for MV-145."""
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

    at_no_exp = mv145.At(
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
    )
    pinned = mv145._pinned_paths(at_no_exp)
    exp = {k: mtm._sha256_file(p) for k, p in pinned.items()}
    return at_no_exp._replace(expected_sha256=exp), exp


class TestMv145Verdicts(unittest.TestCase):
    """Exhaustive boundary tests for all 3 D-179 frozen verdict axes."""

    def _base_kw(self) -> dict:
        return dict(
            cent_disc_pr=(-0.01, 0.01),
            cent_disc_f20=(-0.01, 0.01),
            cent_pub_pr=(-0.01, 0.01),
            cent_pub_f20=(-0.01, 0.01),
            oof_disc_pr=(-0.01, 0.01),
            oof_disc_f20=(-0.01, 0.01),
            oof_pub_pr=(-0.01, 0.01),
            oof_pub_f20=(-0.01, 0.01),
            oof_disc_p_r50=0.40,
            oof_disc_r_r50=0.55,
            oof_disc_ff_r50=2.5,
            oof_pub_p_r50=0.40,
            oof_pub_r_r50=0.55,
            oof_pub_ff_r50=2.5,
            oof_disc_f20_lo=0.50,
            oof_pub_f20_lo=0.50,
        )

    def test_centered_margin_verdict_boundaries(self) -> None:
        # Both splits PR-AUC ci_lo > 0 and neither f20 ci_hi < 0 -> centering_improves_flagging
        kw = self._base_kw()
        kw.update(
            cent_disc_pr=(0.01, 0.08),
            cent_disc_f20=(-0.02, 0.04),
            cent_pub_pr=(0.005, 0.06),
            cent_pub_f20=(-0.03, 0.00),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['centered_margin_verdict'], 'centering_improves_flagging')

        # Harm on funnel_recall_at_20pct overrides PR-AUC gain -> centering_harms_flagging
        kw = self._base_kw()
        kw.update(
            cent_disc_pr=(0.02, 0.08),
            cent_disc_f20=(-0.05, -0.001),
            cent_pub_pr=(0.02, 0.08),
            cent_pub_f20=(0.01, 0.05),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['centered_margin_verdict'], 'centering_harms_flagging')

        # Strict > 0.0 boundary: ci_lo == 0.0 -> no_clear_centering_flagging_gain
        kw = self._base_kw()
        kw.update(
            cent_disc_pr=(0.0, 0.08),
            cent_disc_f20=(0.01, 0.05),
            cent_pub_pr=(0.01, 0.08),
            cent_pub_f20=(0.01, 0.05),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['centered_margin_verdict'], 'no_clear_centering_flagging_gain')

        # Only one split positive -> no_clear_centering_flagging_gain
        kw = self._base_kw()
        kw.update(
            cent_disc_pr=(0.02, 0.08),
            cent_disc_f20=(0.01, 0.05),
            cent_pub_pr=(-0.01, 0.04),
            cent_pub_f20=(0.01, 0.05),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['centered_margin_verdict'], 'no_clear_centering_flagging_gain')

        # NaN fails closed -> no_clear_centering_flagging_gain
        kw = self._base_kw()
        kw.update(
            cent_disc_pr=(math.nan, 0.08),
            cent_disc_f20=(0.01, 0.05),
            cent_pub_pr=(0.02, 0.08),
            cent_pub_f20=(0.01, 0.05),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['centered_margin_verdict'], 'no_clear_centering_flagging_gain')

    def test_fast_oof_over_centered_verdict_boundaries(self) -> None:
        # Both splits PR-AUC ci_lo > 0 and no harm -> fast_oof_improves_flagging
        kw = self._base_kw()
        kw.update(
            oof_disc_pr=(0.005, 0.05),
            oof_disc_f20=(-0.01, 0.04),
            oof_pub_pr=(0.002, 0.04),
            oof_pub_f20=(-0.02, 0.00),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_oof_over_centered_verdict'], 'fast_oof_improves_flagging')

        # Only Discovery PR-AUC ci_lo > 0, no harm -> partial_fast_oof_gain
        kw = self._base_kw()
        kw.update(
            oof_disc_pr=(0.005, 0.05),
            oof_disc_f20=(-0.01, 0.04),
            oof_pub_pr=(-0.01, 0.04),
            oof_pub_f20=(-0.02, 0.03),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_oof_over_centered_verdict'], 'partial_fast_oof_gain')

        # Only Public PR-AUC ci_lo > 0, no harm -> partial_fast_oof_gain
        kw = self._base_kw()
        kw.update(
            oof_disc_pr=(-0.01, 0.04),
            oof_disc_f20=(-0.01, 0.04),
            oof_pub_pr=(0.005, 0.05),
            oof_pub_f20=(-0.02, 0.03),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_oof_over_centered_verdict'], 'partial_fast_oof_gain')

        # Discovery positive, Public funnel harmed -> fast_oof_harms_flagging
        kw = self._base_kw()
        kw.update(
            oof_disc_pr=(0.02, 0.06),
            oof_disc_f20=(0.01, 0.05),
            oof_pub_pr=(-0.01, 0.02),
            oof_pub_f20=(-0.05, -0.001),
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_oof_over_centered_verdict'], 'fast_oof_harms_flagging')

        # Neither positive, no harm -> no_gain_over_centered_margin
        kw = self._base_kw()
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_oof_over_centered_verdict'], 'no_gain_over_centered_margin')

    def test_fast_operational_bar_verdict_boundaries(self) -> None:
        # Exact G-05 bar on both splits -> fast_clears_g05_bar
        kw = self._base_kw()
        kw.update(
            oof_disc_p_r50=0.70, oof_disc_r_r50=0.50, oof_disc_ff_r50=1.0,
            oof_pub_p_r50=0.70, oof_pub_r_r50=0.50, oof_pub_ff_r50=1.0,
            oof_disc_f20_lo=0.40, oof_pub_f20_lo=0.40,
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_operational_bar_verdict'], 'fast_clears_g05_bar')

        # Misses FF/doc bar on Public, but funnel_recall_at_20pct ci_lo >= 0.70 on both -> fast_funnel_ready_needs_slow_verifier
        kw = self._base_kw()
        kw.update(
            oof_disc_p_r50=0.75, oof_disc_r_r50=0.55, oof_disc_ff_r50=0.8,
            oof_pub_p_r50=0.75, oof_pub_r_r50=0.55, oof_pub_ff_r50=1.01,
            oof_disc_f20_lo=0.70, oof_pub_f20_lo=0.70,
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_operational_bar_verdict'], 'fast_funnel_ready_needs_slow_verifier')

        # Misses G-05 bar and one split funnel ci_lo < 0.70 -> fast_insufficient_for_funnel
        kw = self._base_kw()
        kw.update(
            oof_disc_p_r50=0.69, oof_disc_r_r50=0.55, oof_disc_ff_r50=0.8,
            oof_pub_p_r50=0.75, oof_pub_r_r50=0.55, oof_pub_ff_r50=0.8,
            oof_disc_f20_lo=0.75, oof_pub_f20_lo=0.699,
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_operational_bar_verdict'], 'fast_insufficient_for_funnel')

        # Non-finite fails closed -> fast_insufficient_for_funnel
        kw = self._base_kw()
        kw.update(
            oof_disc_p_r50=None, oof_disc_r_r50=0.55, oof_disc_ff_r50=0.8,
            oof_pub_p_r50=0.75, oof_pub_r_r50=0.55, oof_pub_ff_r50=0.8,
            oof_disc_f20_lo=0.75, oof_pub_f20_lo=math.nan,
        )
        v = mv145.evaluate_verdicts(**kw)
        self.assertEqual(v['fast_operational_bar_verdict'], 'fast_insufficient_for_funnel')


class TestMv145FreezeAndIsolation(unittest.TestCase):
    """Test Step 1 blind freeze, mutation detection, alignment, and isolation refusals."""

    def test_freeze_is_blind_never_calls_np_load_and_detects_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv145.freeze(at)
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

                vf = mv145.verify_freeze(at)
                self.assertTrue(vf['ok'])
                self.assertEqual(vf['freeze_sha256'], frz['freeze_sha256'])

            # Unexpected extra file triggers refusal
            extra = at.out / 'extra.txt'
            extra.write_text('oops', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv145.verify_freeze(at)
            extra.unlink()

            # Mutated pinned input triggers refusal
            (at.mv135_dir / 'results.json').write_text('{"mutated": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv145.verify_freeze(at)

    def test_refuses_test_half_mv33_disc_pub_overlap_and_missing_bge(self) -> None:
        for flag in ('overlap_test_half', 'overlap_mv33', 'overlap_disc_pub', 'drop_one_pub_bge'):
            with tempfile.TemporaryDirectory() as td:
                at, _ = _build_synthetic_workspace(Path(td), **{flag: True})
                with self.assertRaises(SystemExit, msg=f'expected refusal for {flag}'):
                    mv145.freeze(at)

    def test_run_refuses_without_valid_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            with self.assertRaises(SystemExit):
                mv145.run(at, bootstrap_draws=50)


class TestMv145DenominatorAndMetrics(unittest.TestCase):
    """Test operational denominator LOO math (zero leakage), funnel recall ties, and paired bootstrap."""

    def test_operational_denominator_exact_loo_centroid_no_leakage(self) -> None:
        # 1 section, 3 paragraphs: p0 has 2 sentences (edge case |p_src|==2), p1 has 2, p2 has 2.
        # Planted intruder: p_src=0, intr_idx=0 -> moved into p_dest=1.
        v00 = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # planted positive s*
        v01 = np.array([0.8, 0.6, 0.0], dtype=np.float64)  # remaining in p0
        v10 = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # p1
        v11 = np.array([0.0, 0.8, 0.6], dtype=np.float64)  # p1
        v20 = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # p2
        v21 = np.array([0.6, 0.0, 0.8], dtype=np.float64)  # p2

        def _rec(s_idx: int, v: np.ndarray) -> dict:
            return {
                'doc': 'd0',
                'section': 's0',
                'sentence': s_idx,
                'fold': 0,
                'vectors': {'v': v},
            }

        paras = {
            0: [_rec(0, v00), _rec(1, v01)],
            1: [_rec(2, v10), _rec(3, v11)],
            2: [_rec(4, v20), _rec(5, v21)],
        }
        sections = [(('d0', 's0'), paras)]
        intruders = {('d0', 's0'): (0, 0, 1)}

        den = mv145._extract_operational_arm_scores(sections, intruders, 'v')
        self.assertEqual(len(den['y']), 6)
        self.assertEqual(int(np.sum(den['y'] == 1)), 1)
        self.assertEqual(int(np.sum(den['y'] == 0)), 5)

        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        # Check planted positive (index 0, sentence 0):
        # Foreign own centroid = mean(p1) = (v10 + v11)/2 (NO v00!)
        # Other p0 centroid = mean(p0 \ {v00}) = v01 (NO v00!)
        # Other p2 centroid = mean(p2) = (v20 + v21)/2
        mu_p1 = 0.5 * (v10 + v11)
        mu_p0_wo_s = v01
        mu_p2 = 0.5 * (v20 + v21)
        exp_pos_own = _cos(v00, mu_p1)
        exp_pos_other = max(_cos(v00, mu_p0_wo_s), _cos(v00, mu_p2))
        exp_pos_margin = exp_pos_other - exp_pos_own

        pos_idx = int(np.flatnonzero(den['y'] == 1)[0])
        self.assertEqual(pos_idx, 0)
        self.assertAlmostEqual(float(den['own_sim'][pos_idx]), exp_pos_own, places=12)
        self.assertAlmostEqual(float(den['margin'][pos_idx]), exp_pos_margin, places=12)

        # Check unperturbed negative in p0 (index 1, sentence 1):
        # Own LOO centroid = mean(p0 \ {v01}) = v00
        # Other centroids = mean(p1), mean(p2)
        exp_neg1_own = _cos(v01, v00)
        exp_neg1_other = max(_cos(v01, mu_p1), _cos(v01, mu_p2))
        self.assertAlmostEqual(float(den['own_sim'][1]), exp_neg1_own, places=12)
        self.assertAlmostEqual(float(den['margin'][1]), exp_neg1_other - exp_neg1_own, places=12)

        # Check within-section z-score matches (margin - mean) / std
        m_arr = den['margin']
        exp_z = (m_arr - m_arr.mean()) / m_arr.std(ddof=0)
        np.testing.assert_allclose(den['margin_sec_z'], exp_z, atol=1e-12)

        # Identical vectors -> std == 0 -> margin_sec_z MUST be all 0.0
        same_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        paras_const = {
            0: [_rec(0, same_v), _rec(1, same_v)],
            1: [_rec(2, same_v), _rec(3, same_v)],
        }
        den_const = mv145._extract_operational_arm_scores(
            [(('d0', 's0'), paras_const)], {('d0', 's0'): (0, 0, 1)}, 'v',
        )
        np.testing.assert_array_equal(den_const['margin_sec_z'], np.zeros(4, dtype=np.float64))

    def test_funnel_recall_deterministic_ties_and_weights(self) -> None:
        # 10 items, 2 positives at top -> top 20% (2 items) has recall 1.0, top 15% (1.5 items) has recall 0.75
        scores = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
        self.assertAlmostEqual(mv145.compute_funnel_recall(scores, y, 0.20), 1.0, places=12)
        self.assertAlmostEqual(mv145.compute_funnel_recall(scores, y, 0.15), 0.75, places=12)

        # Constant scores (all tied) -> exact deterministic tie-splitting equals budget frac
        const_scores = np.zeros(10, dtype=np.float64)
        self.assertAlmostEqual(mv145.compute_funnel_recall(const_scores, y, 0.20), 0.20, places=12)
        self.assertAlmostEqual(mv145.compute_funnel_recall(const_scores, y, 0.15), 0.15, places=12)

        # Boundary tie group: top 4 items tied (2 pos, 2 neg), budget 20% = 2 items -> 1.0 pos / 2 = 0.50
        tied_scores = np.array([5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        y_tied = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8)
        r_orig = mv145.compute_funnel_recall(tied_scores, y_tied, 0.20)
        self.assertAlmostEqual(r_orig, 0.50, places=12)
        # Permutation invariance
        perm = np.array([3, 7, 0, 5, 1, 9, 2, 4, 8, 6])
        self.assertAlmostEqual(
            mv145.compute_funnel_recall(tied_scores[perm], y_tied[perm], 0.20),
            r_orig,
            places=12,
        )

    def test_paired_bootstrap_delta_exact_same_draws(self) -> None:
        docs = ['d0', 'd0', 'd0', 'd0', 'd1', 'd1', 'd1', 'd1', 'd2', 'd2', 'd2', 'd2']
        all_docs = ['d0', 'd1', 'd2']
        y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8)
        sa = np.array([0.9, 0.1, 0.2, 0.3, 0.8, 0.2, 0.1, 0.3, 0.95, 0.2, 0.1, 0.05])
        sb = np.array([0.2, 0.5, 0.6, 0.1, 0.3, 0.7, 0.4, 0.2, 0.1, 0.8, 0.5, 0.3])

        # Identical arms -> exact 0.0 delta and [0.0, 0.0] CI
        d_zero = mv145.paired_operational_deltas_bootstrap(
            sa, sa, y, docs, all_docs=all_docs, bootstrap_draws=50, bootstrap_seed=145102,
        )
        for m in ('pr_auc', 'roc_auc', 'funnel_recall_at_20pct'):
            self.assertAlmostEqual(d_zero[m]['figure'], 0.0, places=12)
            self.assertAlmostEqual(d_zero[m]['ci_lo'], 0.0, places=12)
            self.assertAlmostEqual(d_zero[m]['ci_hi'], 0.0, places=12)

        # Strictly better arm A vs worse arm B -> positive delta
        d_pos = mv145.paired_operational_deltas_bootstrap(
            sa, sb, y, docs, all_docs=all_docs, bootstrap_draws=50, bootstrap_seed=145102,
        )
        self.assertGreater(d_pos['pr_auc']['figure'], 0.5)
        self.assertGreater(d_pos['roc_auc']['figure'], 0.5)
        self.assertGreater(d_pos['funnel_recall_at_20pct']['figure'], 0.5)


class TestMv145StrictNoLeakage(unittest.TestCase):
    """Test strict training-fold-only logistic fitting, C selection, scaling, PCA, and thresholds."""

    def test_fast_oof_logistic_and_thresholds_zero_test_fold_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv145.freeze(at)
            disc_recs, _ = mv145._load_all_records(at)
            disc_elig, _ = mv145._build_aligned_eligible(disc_recs)
            intruders = mv145._sample_intruders(disc_elig, seed=mv145.DISCOVERY_INTRUDER_SEED)

            X, y, docs, folds = mv145._build_fast_feature_matrix(disc_elig, intruders)
            all_docs = sorted({r['doc'] for r in disc_recs})
            fold_of_doc = {r['doc']: r['fold'] for r in disc_recs}

            # Fit fold 0 model and thresholds on original data
            tr0 = folds != 0
            tr0_docs = [d for d in all_docs if fold_of_doc[d] != 0]
            fit_orig = mv145._fit_fast_logistic_on_train(X[tr0], y[tr0], folds[tr0], len(tr0_docs))

            # Mutate ALL features in fold 0 test rows arbitrarily -> fold 0 model & thresholds MUST NOT change
            X_mut = X.copy()
            X_mut[folds == 0] = 9999.0
            fit_after = mv145._fit_fast_logistic_on_train(X_mut[tr0], y[tr0], folds[tr0], len(tr0_docs))

            self.assertEqual(fit_orig['selected_C'], fit_after['selected_C'])
            self.assertEqual(fit_orig['tau_r50'], fit_after['tau_r50'])
            self.assertEqual(fit_orig['tau_1ff'], fit_after['tau_1ff'])
            self.assertEqual(fit_orig['mean'], fit_after['mean'])
            self.assertEqual(fit_orig['std'], fit_after['std'])
            self.assertEqual(fit_orig['b'], fit_after['b'])
            self.assertEqual(fit_orig['w'], fit_after['w'])

            # Tie-breaking toward smaller C: all-zero features -> identical PR-AUC across C -> selects C=0.1
            X_zero = np.zeros_like(X[tr0])
            fit_tie = mv145._fit_fast_logistic_on_train(X_zero, y[tr0], folds[tr0], len(tr0_docs))
            self.assertEqual(fit_tie['selected_C'], min(mv145.C_GRID))

    def test_aligned_eligible_excludes_teacher_disagreed_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(Path(td))
            mv145.freeze(at)
            disc_recs, pub_recs = mv145._load_all_records(at)
            disc_elig, disc_elig_keys = mv145._build_aligned_eligible(disc_recs)
            pub_elig, pub_elig_keys = mv145._build_aligned_eligible(pub_recs)
            self.assertEqual(len(disc_elig), 20)
            self.assertEqual(len(disc_elig_keys), 239)
            self.assertNotIn(('disc_doc_00', 'sec_0', 6), disc_elig_keys)
            self.assertEqual(len(pub_elig), 20)
            self.assertEqual(len(pub_elig_keys), 239)
            self.assertNotIn(('pub_doc_00', 'sec_0', 6), pub_elig_keys)


class TestMv145SyntheticEndToEnd(unittest.TestCase):
    """End-to-end synthetic Step 2 test verifying all arms, operational metrics, deltas, and verdicts."""

    def test_synthetic_end_to_end_run_all_arms_metrics_deltas_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at, _ = _build_synthetic_workspace(
                Path(td),
                role_signal=True,
                mark_signal=True,
                bge_signal=True,
                doc_shift_scale=12.0,
                bge_noise=1.2,
            )
            with mock.patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')):
                mv145.freeze(at)
                res = mv145.run(at, bootstrap_draws=60)
                vf2 = mv145.verify_freeze(at, allow_step2=True)
                self.assertTrue(vf2['ok'])
                self.assertEqual(vf2['files'], ['freeze.json', 'results.json'])

            self.assertTrue(res['provisional'])
            self.assertTrue(res['not_g05_pass'])
            self.assertEqual(res['cloud_spend_usd'], 0.0)

            expected_arms = (
                'bge_only_margin',
                'bge_centered_margin',
                'd161_margin',
                'fast_oof_logistic',
                'bge_centered_pca256_margin',
                'bge_centered_pca128_margin',
                'bge_centered_margin_sec_z',
            )
            expected_deltas = (
                'bge_centered_margin_minus_bge_only_margin',
                'fast_oof_logistic_minus_bge_centered_margin',
                'fast_oof_logistic_minus_bge_only_margin',
                'fast_oof_logistic_minus_d161_margin',
            )
            for split_name in ('discovery_cv', 'public_ood'):
                sp = res['splits'][split_name]
                self.assertEqual(sp['counts']['eligible_sections'], 20)
                self.assertEqual(sp['counts']['eligible_sentences'], 239)
                self.assertEqual(sp['counts']['n_positives'], 20)
                self.assertEqual(sp['counts']['n_negatives'], 219)

                for arm in expected_arms:
                    self.assertIn(arm, sp['arms'])
                    a_res = sp['arms'][arm]
                    for m in (
                        'pr_auc',
                        'roc_auc',
                        'funnel_recall_at_20pct',
                        'funnel_recall_at_15pct',
                        'precision_at_r50',
                        'recall_at_r50',
                        'ff_per_doc_at_r50',
                        'precision_at_1ff',
                        'recall_at_1ff',
                        'ff_per_doc_at_1ff',
                    ):
                        self.assertIn(m, a_res)
                    self.assertTrue(math.isfinite(a_res['pr_auc']['figure']))
                    self.assertTrue(math.isfinite(a_res['roc_auc']['figure']))
                    self.assertTrue(math.isfinite(a_res['funnel_recall_at_20pct']['figure']))
                    self.assertIn('oracle_descriptive', a_res)
                    self.assertIn('ff_per_doc_at_r50_oracle', a_res['oracle_descriptive'])
                    self.assertIn('recall_at_1ff_oracle', a_res['oracle_descriptive'])

                # Strong doc_shift_scale=8.0 -> bge_centered_margin beats bge_only_margin
                self.assertGreater(
                    sp['arms']['bge_centered_margin']['pr_auc']['figure'],
                    sp['arms']['bge_only_margin']['pr_auc']['figure'],
                )

                for delta_name in expected_deltas:
                    self.assertIn(delta_name, sp['paired_deltas'])
                    for m in ('pr_auc', 'roc_auc', 'funnel_recall_at_20pct'):
                        d_obj = sp['paired_deltas'][delta_name][m]
                        self.assertTrue(math.isfinite(d_obj['figure']))
                        self.assertLessEqual(d_obj['ci_lo'], d_obj['ci_hi'] + 1e-12)

            self.assertIn(
                res['verdicts']['centered_margin_verdict'],
                ('centering_improves_flagging', 'centering_harms_flagging', 'no_clear_centering_flagging_gain'),
            )
            self.assertIn(
                res['verdicts']['fast_oof_over_centered_verdict'],
                (
                    'fast_oof_improves_flagging',
                    'partial_fast_oof_gain',
                    'fast_oof_harms_flagging',
                    'no_gain_over_centered_margin',
                ),
            )
            self.assertIn(
                res['verdicts']['fast_operational_bar_verdict'],
                (
                    'fast_clears_g05_bar',
                    'fast_funnel_ready_needs_slow_verifier',
                    'fast_insufficient_for_funnel',
                ),
            )


if __name__ == '__main__':
    unittest.main()
