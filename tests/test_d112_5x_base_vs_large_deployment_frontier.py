"""Unit tests for MV-95: D-112 5x ModernBERT-base vs ModernBERT-large deployment frontier."""
from __future__ import annotations

import builtins
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_5x_base_vs_large_deployment_frontier as frontier
from experiments import d112_5x_g04_operational_discovery as op
from experiments import d112_g03_embedding_discovery as g03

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
MARKS = list(op.MARKS)
PASSING_MARKS = list(op.PASSING_MARKS)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True) + '\n').encode('utf-8')
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = ''.join(json.dumps(r) + '\n' for r in rows).encode('utf-8')
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _sha256_bytes(data)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _build_synthetic_fixture(
    root: Path,
    *,
    seed: int = 95,
    n_docs: int = 10,
    dim_base: int = 12,
    dim_large: int = 16,
    opaque_real_data_blobs: bool = False,
) -> dict:
    """Build a complete self-consistent synthetic mv88/mv84/mv90/mv92/mv33/model tree."""
    rng = np.random.default_rng(seed)
    mv88_dir = root / 'mv88'
    mv84_dir = root / 'mv84'
    mv90_dir = root / 'mv90'
    mv92_dir = root / 'mv92'
    mv33_dir = root / 'mv33'
    mb_base_dir = root / 'models' / 'modernbert_base'
    mb_large_dir = root / 'models' / 'modernbert_large'

    for d in (mv88_dir, mv84_dir, mv90_dir, mv92_dir, mv33_dir, mb_base_dir, mb_large_dir):
        d.mkdir(parents=True, exist_ok=True)

    _write_jsonl(mv33_dir / 'sections.jsonl', [{'doc': 'mv33_holdout_0', 'section': 's0'}])

    # 10 docs across 5 folds (2 docs/fold), 2 sections/doc = 20 sections, 6 sents/sec = 120 sents
    sections_rows: list[dict] = []
    table_rows: list[dict] = []
    slice_entries: dict[str, str] = {}
    eval_indices: list[int] = []
    role_y: list[int | None] = []
    mark_y: dict[str, list[int | None]] = {m: [] for m in MARKS}
    folds_list: list[int] = []
    docs_list: list[str] = []

    cur_idx = 0
    for d_i in range(n_docs):
        doc_id = f'synth_doc_{d_i:02d}'
        fold = d_i % 5
        for sec_i in range(2):
            sec_id = f'sec_{sec_i}'
            paras = []
            s_local = 0
            for p_i in range(2):
                frame = []
                for k in range(3):
                    text = f'Synth sentence {d_i} {sec_i} {p_i} {k}.'
                    frame.append(text)
                    r_idx = (d_i * 3 + sec_i * 2 + p_i + k) % 9
                    agreed = ((d_i + sec_i + p_i + k) % 7) != 0
                    if agreed:
                        r_name = ROLES[r_idx]
                        role_cell = {'A': r_name, 'B': r_name, 'soft': {r_name: 1.0}}
                        role_y.append(r_idx)
                    else:
                        r_a = ROLES[r_idx]
                        r_b = ROLES[(r_idx + 1) % 9]
                        role_cell = {'A': r_a, 'B': r_b, 'soft': {r_a: 0.5, r_b: 0.5}}
                        role_y.append(None)

                    marks_cell = {}
                    for m_i, m in enumerate(MARKS):
                        pos = int(((d_i + sec_i + p_i + k + m_i) % 5) == 0)
                        marks_cell[m] = {'A': 'yes' if pos else 'no', 'B': 'yes' if pos else 'no'}
                        mark_y[m].append(pos)

                    table_rows.append({
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': s_local,
                        'fold': fold,
                        'use': 'main',
                        'counts': True,
                        'role': role_cell,
                        'marks': marks_cell,
                    })
                    slice_entries[f'{doc_id}\t{sec_id}\t{s_local}'] = 'mv64'
                    eval_indices.append(cur_idx)
                    folds_list.append(fold)
                    docs_list.append(doc_id)
                    cur_idx += 1
                    s_local += 1
                paras.append({'frame': frame})
            sections_rows.append({'doc': doc_id, 'section': sec_id, 'paragraphs': paras})

    n_total = cur_idx

    def _make_probs(quality_scale: float, rng_local: np.random.Generator) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        role_seeds = np.zeros((3, n_total, 9), dtype=np.float32)
        for s in range(3):
            logits = rng_local.normal(0.0, 0.45, size=(n_total, 9))
            for i, y in enumerate(role_y):
                if y is not None:
                    logits[i, y] += quality_scale
            role_seeds[s] = _softmax(logits).astype(np.float32)
        arrays['shared__role'] = role_seeds
        for m in MARKS:
            m_seeds = np.zeros((3, n_total, 2), dtype=np.float32)
            for s in range(3):
                z = rng_local.normal(-1.4, 0.35, size=n_total)
                for i, y in enumerate(mark_y[m]):
                    if y == 1:
                        z[i] += quality_scale + 1.0
                p1 = _sigmoid(z)
                m_seeds[s, :, 0] = (1.0 - p1).astype(np.float32)
                m_seeds[s, :, 1] = p1.astype(np.float32)
            arrays[f'shared__{m}'] = m_seeds
        return arrays

    mv88_sha: dict[str, str] = {}
    mv84_sha: dict[str, str] = {}

    # Shared dataset files
    mv88_sha['sections_compat.jsonl'] = _write_jsonl(mv88_dir / 'sections_compat.jsonl', sections_rows)
    mv88_sha['table_compat.jsonl'] = _write_jsonl(mv88_dir / 'table_compat.jsonl', table_rows)
    mv88_sha['slice_map.json'] = _write_json(mv88_dir / 'slice_map.json', {'entries': slice_entries})
    mv84_sha['table_compat.jsonl'] = _write_jsonl(mv84_dir / 'table_compat.jsonl', table_rows)

    for tag, d_path, sha_map, seeds_tuple, q_scale in (
        ('mv88', mv88_dir, mv88_sha, frontier.MV88_SEEDS, 2.2),
        ('mv84', mv84_dir, mv84_sha, frontier.MV84_SEEDS, 2.6),
    ):
        sha_map['config.json'] = _write_json(d_path / 'config.json', {
            'encoder': {'kind': 'hf', 'model_dir': str(mb_base_dir if tag == 'mv88' else mb_large_dir)},
            'input': {'max_tokens': 2048, 'include_heading_and_para_marks': False},
            'training': {'seeds': list(seeds_tuple), 'dropout': 0.1},
        })
        sha_map['plan.json'] = _write_json(d_path / 'plan.json', {
            'row': tag.upper(),
            'folds': 5,
            'roles': ROLES,
            'marks': MARKS,
            'active_heads': ['role', *MARKS],
            'skip_marks': [],
            'arms': ['shared'],
            'class_share_loss': True,
            'code_sha256': '0' * 64,
            'counts': {'n_eval': n_total},
            'files': {'table': 'table_compat.jsonl', 'sections': 'sections_compat.jsonl'},
            'files_sha256': {
                'table': sha_map['table_compat.jsonl'],
                'sections': mv88_sha['sections_compat.jsonl'],
            },
            'targets_sha256': '0' * 64,
            'token_ids_sha256': '0' * 64,
        })
        if opaque_real_data_blobs:
            sha_map['predictions.npz'] = _write_bytes(d_path / 'predictions.npz', f'OPAQUE_{tag}_NPZ'.encode())
            sha_map['results.json'] = _write_bytes(d_path / 'results.json', f'NOT_JSON_{tag}'.encode())
        else:
            probs = _make_probs(q_scale, np.random.default_rng(seed + (88 if tag == 'mv88' else 84)))
            np.savez(d_path / 'predictions.npz', **probs)
            sha_map['predictions.npz'] = _sha256_bytes((d_path / 'predictions.npz').read_bytes())
            sha_map['results.json'] = _write_json(d_path / 'results.json', {'tag': tag, 'synthetic': True})
        sha_map['predictions.json'] = _write_json(d_path / 'predictions.json', {
            'complete': True,
            'short': [],
            'nonfinite': [],
            'plan_sha256': sha_map['plan.json'],
            'predictions_sha256': sha_map['predictions.npz'],
        })
        sha_map['freeze.json'] = _write_json(d_path / 'freeze.json', {'row': tag.upper(), 'synthetic': True})

    # Checkpoints: mv88 fold-0..4 (30 files), mv84 fold-0 (6 files)
    for k in range(5):
        for s in frontier.MV88_SEEDS:
            rel_s = f'fold-{k}/shared-s{s}.safetensors'
            rel_j = f'fold-{k}/shared-s{s}.json'
            mv88_sha[rel_s] = _write_bytes(mv88_dir / rel_s, f'mv88-f{k}-s{s}'.encode())
            mv88_sha[rel_j] = _write_json(mv88_dir / rel_j, {'fold': k, 'seed': s})
    for s in frontier.MV84_SEEDS:
        rel_s = f'fold-0/shared-s{s}.safetensors'
        rel_j = f'fold-0/shared-s{s}.json'
        mv84_sha[rel_s] = _write_bytes(mv84_dir / rel_s, f'mv84-f0-s{s}'.encode())
        mv84_sha[rel_j] = _write_json(mv84_dir / rel_j, {'fold': 0, 'seed': s})

    # Local offline models (5 files each)
    mb_base_sha: dict[str, str] = {}
    mb_large_sha: dict[str, str] = {}
    for fname in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'model.safetensors'):
        mb_base_sha[fname] = _write_bytes(mb_base_dir / fname, f'base-{fname}'.encode())
        mb_large_sha[fname] = _write_bytes(mb_large_dir / fname, f'large-{fname}'.encode())

    # Synthetic vectors for mv92 (bge_m3_indep, mv84_oof_hidden) and matching mv90/mv92 results.json
    mv90_sha: dict[str, str] = {}
    mv92_sha: dict[str, str] = {}
    if opaque_real_data_blobs:
        mv90_sha['results.json'] = _write_bytes(mv90_dir / 'results.json', b'NOT_JSON_MV90')
        mv92_sha['results.json'] = _write_bytes(mv92_dir / 'results.json', b'NOT_JSON_MV92')
        mv92_sha['vectors.npz'] = _write_bytes(mv92_dir / 'vectors.npz', b'OPAQUE_MV92_VECTORS')
        synth_mv88_vecs = None
    else:
        # Build class-separable synthetic vectors
        centroids_large = rng.normal(0.0, 1.0, size=(9, dim_large))
        centroids_base = rng.normal(0.0, 1.0, size=(9, dim_base))
        bge_vecs = np.zeros((n_total, dim_large), dtype=np.float32)
        mv84_vecs = np.zeros((n_total, dim_large), dtype=np.float32)
        synth_mv88_vecs = np.zeros((n_total, dim_base), dtype=np.float32)
        for i, y in enumerate(role_y):
            c = y if y is not None else (i % 9)
            bge_vecs[i] = (0.6 * centroids_large[c] + rng.normal(0.0, 0.8, size=dim_large)).astype(np.float32)
            mv84_vecs[i] = (1.8 * centroids_large[c] + rng.normal(0.0, 0.4, size=dim_large)).astype(np.float32)
            synth_mv88_vecs[i] = (1.6 * centroids_base[c] + rng.normal(0.0, 0.45, size=dim_base)).astype(np.float32)
        np.savez(mv92_dir / 'vectors.npz', bge_m3_indep=bge_vecs, mv84_oof_hidden=mv84_vecs)
        mv92_sha['vectors.npz'] = _sha256_bytes((mv92_dir / 'vectors.npz').read_bytes())

        # Compute exact mv90 & mv92 reference point figures so parity checks pass <= 1e-12
        preloaded = op._load_full_records(mv88_dir, role_classes=ROLES, marks=MARKS, label='mv88')
        mv90_ref = frontier._compute_part_a_single_model(
            mv84_dir, role_classes=ROLES, marks=MARKS, bootstrap_draws=20, seed=frontier.PART_A_SEED, label='mv84',
            preloaded_records=preloaded,
        )['mv90_parity_view']
        mv90_sha['results.json'] = _write_json(mv90_dir / 'results.json', mv90_ref)

        agreed_mask = np.array([y is not None for y in role_y], dtype=bool)
        agreed_y = np.array([y for y in role_y if y is not None], dtype=np.int64)
        agreed_docs = [docs_list[i] for i in range(n_total) if role_y[i] is not None]
        agreed_folds = np.array([folds_list[i] for i in range(n_total) if role_y[i] is not None], dtype=np.int64)

        bge_dc = g03.normalize_doc_centred(g03.normalize_raw(bge_vecs.astype(np.float64)), docs_list)
        mv84_raw = g03.normalize_raw(mv84_vecs.astype(np.float64))
        bge_t1 = g03.evaluate_task1_classification(
            bge_dc[agreed_mask], agreed_y, agreed_docs, agreed_folds,
            n_classes=9, l2_lambda=1.0, bootstrap_draws=10, bootstrap_seed=92100,
        )
        bge_t2 = g03.evaluate_task2_retrieval(
            bge_dc[agreed_mask], agreed_y, agreed_docs, bootstrap_draws=10, bootstrap_seed=92200,
        )
        mv84_t1 = g03.evaluate_task1_classification(
            mv84_raw[agreed_mask], agreed_y, agreed_docs, agreed_folds,
            n_classes=9, l2_lambda=1.0, bootstrap_draws=10, bootstrap_seed=92100,
        )
        mv84_t2 = g03.evaluate_task2_retrieval(
            mv84_raw[agreed_mask], agreed_y, agreed_docs, bootstrap_draws=10, bootstrap_seed=92200,
        )
        mv92_ref = {
            'arms': {
                'bge_m3_indep': {
                    'doc_centred': {
                        'task1': g03._strip_private_keys(bge_t1),
                        'task2': g03._strip_private_keys(bge_t2),
                    },
                },
                'mv84_oof_hidden': {
                    'raw': {
                        'task1': g03._strip_private_keys(mv84_t1),
                        'task2': g03._strip_private_keys(mv84_t2),
                    },
                },
            },
        }
        mv92_sha['results.json'] = _write_json(mv92_dir / 'results.json', mv92_ref)

    expected_sha256 = {
        'mv88': mv88_sha,
        'mv84': mv84_sha,
        'mv90': mv90_sha,
        'mv92': mv92_sha,
        'modernbert_base': mb_base_sha,
        'modernbert_large': mb_large_sha,
    }
    return {
        'mv88_dir': mv88_dir,
        'mv84_dir': mv84_dir,
        'mv90_dir': mv90_dir,
        'mv92_dir': mv92_dir,
        'mv33_dir': mv33_dir,
        'mb_base_dir': mb_base_dir,
        'mb_large_dir': mb_large_dir,
        'expected_sha256': expected_sha256,
        'n_total': n_total,
        'n_sections': len(sections_rows),
        'synth_mv88_vecs': synth_mv88_vecs,
    }


class TestMV95Step1BlindnessAndFailClosed(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_torch_and_real_data_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, opaque_real_data_blobs=True)
            out_dir = root / 'out_mv95'
            rec_path = root / 'prereg.json'

            real_import = builtins.__import__
            forbidden = {'torch', 'transformers', 'tokenizers', 'safetensors'}

            def _guarded_import(name, *args, **kwargs):
                if name.split('.')[0] in forbidden:
                    raise AssertionError(f'Step 1 must never import {name}')
                return real_import(name, *args, **kwargs)

            def _forbid_np_load(*args, **kwargs):
                raise AssertionError('Step 1 must never call np.load')

            with mock.patch.object(np, 'load', side_effect=_forbid_np_load), \
                    mock.patch.object(builtins, '__import__', side_effect=_guarded_import):
                frz_res = frontier.freeze(
                    mv88_dir=fx['mv88_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_dir=fx['mv90_dir'],
                    mv92_dir=fx['mv92_dir'],
                    mb_base_dir=fx['mb_base_dir'],
                    mb_large_dir=fx['mb_large_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertEqual(frz_res['files'], ['freeze.json'])
                self.assertFalse(frz_res['step2_run'])
                self.assertFalse(frz_res['predictions_npz_loaded'])
                self.assertFalse(frz_res['vectors_npz_loaded'])
                self.assertFalse(frz_res['results_json_inspected'])
                self.assertFalse(frz_res['labels_inspected'])
                self.assertEqual(frz_res['gpu_runs'], 0)
                self.assertEqual(frz_res['cloud_spend_usd'], 0.0)
                self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ['freeze.json'])

                vf_res = frontier.verify_freeze(
                    out=out_dir,
                    mv88_dir=fx['mv88_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_dir=fx['mv90_dir'],
                    mv92_dir=fx['mv92_dir'],
                    mb_base_dir=fx['mb_base_dir'],
                    mb_large_dir=fx['mb_large_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec_path,
                    expected_sha256=fx['expected_sha256'],
                )
                self.assertTrue(vf_res['ok'])
                self.assertEqual(vf_res['files'], ['freeze.json'])

    def test_fail_closed_on_mutated_upstream_code_prereg_and_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, opaque_real_data_blobs=True)
            out_dir = root / 'out_mv95'
            rec_path = root / 'prereg.json'
            frontier.freeze(
                mv88_dir=fx['mv88_dir'],
                mv84_dir=fx['mv84_dir'],
                mv90_dir=fx['mv90_dir'],
                mv92_dir=fx['mv92_dir'],
                mb_base_dir=fx['mb_base_dir'],
                mb_large_dir=fx['mb_large_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out_dir,
                record_path=rec_path,
                expected_sha256=fx['expected_sha256'],
            )
            kwargs = dict(
                out=out_dir,
                mv88_dir=fx['mv88_dir'],
                mv84_dir=fx['mv84_dir'],
                mv90_dir=fx['mv90_dir'],
                mv92_dir=fx['mv92_dir'],
                mb_base_dir=fx['mb_base_dir'],
                mb_large_dir=fx['mb_large_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=rec_path,
                expected_sha256=fx['expected_sha256'],
            )

            # 1. Extra file in out_dir fails verify-freeze in Step 1 mode
            extra = out_dir / 'stray.txt'
            extra.write_text('stray', encoding='utf-8')
            with self.assertRaises(SystemExit):
                frontier.verify_freeze(**kwargs)
            extra.unlink()

            # 2. Mutated code hash fails verify-freeze
            with mock.patch.object(frontier, '_code_hashes', return_value={'mutated.py': '0' * 64}):
                with self.assertRaises(SystemExit):
                    frontier.verify_freeze(**kwargs)

            # 3. Mutated preregistration bytes fails verify-freeze
            orig_rec = rec_path.read_bytes()
            rec_path.write_bytes(orig_rec + b' ')
            with self.assertRaises(SystemExit):
                frontier.verify_freeze(**kwargs)
            rec_path.write_bytes(orig_rec)

            # 4. Mutated freeze.json fails verify-freeze
            frz_path = out_dir / 'freeze.json'
            orig_frz = frz_path.read_bytes()
            frz_obj = json.loads(orig_frz.decode('utf-8'))
            frz_obj['gpu_runs'] = 1
            frz_path.write_text(json.dumps(frz_obj, indent=2) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                frontier.verify_freeze(**kwargs)
            frz_path.write_bytes(orig_frz)

            # 5. Mutated upstream file fails verify-freeze, extract, and evaluate
            target_up = fx['mv90_dir'] / 'results.json'
            orig_up = target_up.read_bytes()
            target_up.write_bytes(orig_up + b'x')
            with self.assertRaises(SystemExit):
                frontier.verify_freeze(**kwargs)
            with self.assertRaises(SystemExit):
                frontier.extract(**kwargs)
            with self.assertRaises(SystemExit):
                frontier.evaluate(**kwargs)
            target_up.write_bytes(orig_up)


class TestMV95VerdictsExhaustive(unittest.TestCase):
    def _base_inputs(self) -> dict:
        return dict(
            mv88_role_err=0.22,
            mv88_passing_mark_errs={m: 0.06 for m in PASSING_MARKS},
            mv88_minus_mv84_g04_cov_ci_lo=-0.04,
            mv88_minus_bge_p5_ci_lo=0.08,
            mv88_minus_bge_mrr_ci_lo=0.05,
            mv88_minus_mv84_p5_ci_lo=-0.01,
            mv88_k3_p95_ms=42.0,
            mv88_k1_p95_ms=15.0,
            mv84_k3_p95_ms=88.0,
            mv84_k1_p95_ms=31.0,
            mv84_k1_minus_mv88_k3_role_kappa_ci_lo=0.02,
        )

    def test_base_triage_viability_verdict_all_branches(self) -> None:
        inp = self._base_inputs()
        v = frontier.evaluate_verdicts(**inp)
        self.assertEqual(v['base_triage_viability_verdict'], 'base_clears_g04_bounds_and_triage_close_to_large')

        # Boundary equality still clears
        inp_eq = dict(inp, mv88_role_err=0.30, mv88_passing_mark_errs={m: 0.10 for m in PASSING_MARKS}, mv88_minus_mv84_g04_cov_ci_lo=-0.10)
        self.assertEqual(
            frontier.evaluate_verdicts(**inp_eq)['base_triage_viability_verdict'],
            'base_clears_g04_bounds_and_triage_close_to_large',
        )

        # Wider triage gap
        inp_gap = dict(inp, mv88_minus_mv84_g04_cov_ci_lo=-0.1001)
        self.assertEqual(
            frontier.evaluate_verdicts(**inp_gap)['base_triage_viability_verdict'],
            'base_clears_g04_bounds_with_wider_triage_gap',
        )

        # Role error fails bound
        inp_fail_role = dict(inp, mv88_role_err=0.301)
        self.assertEqual(
            frontier.evaluate_verdicts(**inp_fail_role)['base_triage_viability_verdict'],
            'base_fails_g04_visibility_bounds',
        )

        # Passing mark error fails bound
        bad_marks = dict(inp['mv88_passing_mark_errs'])
        bad_marks['hedged'] = 0.101
        inp_fail_mark = dict(inp, mv88_passing_mark_errs=bad_marks)
        self.assertEqual(
            frontier.evaluate_verdicts(**inp_fail_mark)['base_triage_viability_verdict'],
            'base_fails_g04_visibility_bounds',
        )

    def test_base_exemplar_retrieval_verdict_all_branches(self) -> None:
        inp = self._base_inputs()
        self.assertEqual(
            frontier.evaluate_verdicts(**inp)['base_exemplar_retrieval_verdict'],
            'base_oof_matches_large_and_beats_bge',
        )

        # Beats BGE, trails large
        inp_trails = dict(inp, mv88_minus_mv84_p5_ci_lo=-0.031)
        self.assertEqual(
            frontier.evaluate_verdicts(**inp_trails)['base_exemplar_retrieval_verdict'],
            'base_oof_beats_bge_but_trails_large',
        )

        # Fails to beat BGE on P@5 or MRR
        for overrides in (
            {'mv88_minus_bge_p5_ci_lo': 0.0},
            {'mv88_minus_bge_mrr_ci_lo': -0.01},
        ):
            self.assertEqual(
                frontier.evaluate_verdicts(**dict(inp, **overrides))['base_exemplar_retrieval_verdict'],
                'base_oof_fails_to_beat_bge',
            )

    def test_live_latency_budget_and_recommended_fast_layer_all_branches(self) -> None:
        inp = self._base_inputs()
        # Both K=3 under 100ms -> deploy_large_k3
        v = frontier.evaluate_verdicts(**inp)
        self.assertEqual(v['live_latency_budget_verdict'], 'both_k3_under_100ms')
        self.assertEqual(v['recommended_fast_layer_verdict'], 'deploy_large_k3')

        # Large K=3 > 100ms, Large K=1 <= 100ms & beats Base K=3 on role_kappa -> deploy_large_k1
        v2 = frontier.evaluate_verdicts(**dict(
            inp, mv84_k3_p95_ms=120.0, mv84_k1_p95_ms=40.0, mv88_k3_p95_ms=60.0,
            mv84_k1_minus_mv88_k3_role_kappa_ci_lo=0.005,
        ))
        self.assertEqual(v2['live_latency_budget_verdict'], 'base_k3_or_k1_unlocks_100ms_budget')
        self.assertEqual(v2['recommended_fast_layer_verdict'], 'deploy_large_k1')

        # Large K=3 > 100ms, Large K=1 does NOT beat Base K=3, Base K=3 <= 100ms -> deploy_base_k3
        v3 = frontier.evaluate_verdicts(**dict(
            inp, mv84_k3_p95_ms=120.0, mv84_k1_p95_ms=40.0, mv88_k3_p95_ms=60.0,
            mv84_k1_minus_mv88_k3_role_kappa_ci_lo=0.0,
        ))
        self.assertEqual(v3['live_latency_budget_verdict'], 'base_k3_or_k1_unlocks_100ms_budget')
        self.assertEqual(v3['recommended_fast_layer_verdict'], 'deploy_base_k3')

        # Both K=3 > 100ms, Base K=1 <= 100ms, Large K=1 > 100ms -> base_k3_or_k1_unlocks & deploy_base_k1
        v4 = frontier.evaluate_verdicts(**dict(
            inp, mv84_k3_p95_ms=180.0, mv84_k1_p95_ms=110.0, mv88_k3_p95_ms=115.0, mv88_k1_p95_ms=45.0,
        ))
        self.assertEqual(v4['live_latency_budget_verdict'], 'base_k3_or_k1_unlocks_100ms_budget')
        self.assertEqual(v4['recommended_fast_layer_verdict'], 'deploy_base_k1')

        # Neither K=3 nor Base K=1 under 100ms -> only_k1_or_neither_under_100ms & deploy_base_k1
        v5 = frontier.evaluate_verdicts(**dict(
            inp, mv84_k3_p95_ms=250.0, mv84_k1_p95_ms=120.0, mv88_k3_p95_ms=150.0, mv88_k1_p95_ms=105.0,
        ))
        self.assertEqual(v5['live_latency_budget_verdict'], 'only_k1_or_neither_under_100ms')
        self.assertEqual(v5['recommended_fast_layer_verdict'], 'deploy_base_k1')

        # None / NaN mv84_k3_p95_ms must NOT be treated as > 100.0 (M1)
        for missing_l_k3 in (None, float('nan')):
            v_missing = frontier.evaluate_verdicts(**dict(
                inp, mv84_k3_p95_ms=missing_l_k3, mv84_k1_p95_ms=110.0, mv88_k3_p95_ms=115.0, mv88_k1_p95_ms=45.0,
            ))
            self.assertEqual(v_missing['live_latency_budget_verdict'], 'only_k1_or_neither_under_100ms')
            self.assertNotEqual(v_missing['live_latency_budget_verdict'], 'base_k3_or_k1_unlocks_100ms_budget')


class TestMV95PlanHeadClassesExtraction(unittest.TestCase):
    def test_head_classes_from_real_mtm_plan_schema(self) -> None:
        real_schema_plan = {
            'active_heads': ['role', *MARKS],
            'arms': ['shared'],
            'class_share_loss': True,
            'code_sha256': '0' * 64,
            'counts': {'n_eval': 6037},
            'files': {'table': 'table_compat.jsonl', 'sections': 'sections_compat.jsonl'},
            'files_sha256': {'table': 'a' * 64, 'sections': 'b' * 64},
            'folds': 5,
            'marks': MARKS,
            'roles': ROLES,
            'row': 'MV-88',
            'skip_marks': [],
            'targets_sha256': 'c' * 64,
            'token_ids_sha256': 'd' * 64,
        }
        self.assertNotIn('heads', real_schema_plan)
        self.assertNotIn('head_classes', real_schema_plan)
        hc = frontier._head_classes_from_plan(real_schema_plan)
        self.assertEqual(list(hc.keys()), ['role', *MARKS])
        self.assertEqual(hc['role'], ROLES)
        self.assertEqual(len(hc['role']), 9)
        for m in MARKS:
            self.assertEqual(hc[m], ['no', 'yes'])

        # Legacy/explicit dict formats remain supported
        self.assertEqual(
            frontier._head_classes_from_plan({'heads': {'role': {'classes': ROLES}, 'hedged': {'classes': ['no', 'yes']}}}),
            {'role': ROLES, 'hedged': ['no', 'yes']},
        )
        self.assertEqual(
            frontier._head_classes_from_plan({'head_classes': {'role': ROLES, 'hedged': ['no', 'yes']}}),
            {'role': ROLES, 'hedged': ['no', 'yes']},
        )


class TestMV95PartCLatencyAndCudaSyncOrder(unittest.TestCase):
    def test_cuda_peak_memory_reset_syncs_before_and_after(self) -> None:
        events: list[str] = []

        class _FakeCuda:
            def synchronize(self, dev):
                events.append(f'sync:{dev}')

            def reset_peak_memory_stats(self, dev):
                events.append(f'reset:{dev}')

        class _FakeTorch:
            cuda = _FakeCuda()

        frontier._reset_cuda_peak_memory(_FakeTorch(), 'cuda:0')
        self.assertEqual(events, ['sync:cuda:0', 'reset:cuda:0', 'sync:cuda:0'])

    def test_summarize_latency_timings_and_cluster_bootstrap(self) -> None:
        # 20 sections across 10 docs
        doc_ids = [f'doc_{i // 2}' for i in range(20)]
        ms = np.array([20.0 + 5.0 * i for i in range(20)], dtype=np.float64)  # 20..115 ms
        summary = frontier.summarize_latency_timings(
            ms, doc_ids, peak_vram_mb=1450.5, warmup_sections=10,
            bootstrap_draws=200, seed=frontier.PART_C_SEED,
        )
        self.assertEqual(summary['n_sections'], 20)
        self.assertEqual(summary['warmup_sections'], 10)
        self.assertAlmostEqual(summary['median_ms_per_section'], float(np.median(ms)), places=10)
        self.assertAlmostEqual(summary['p95_ms_per_section'], float(np.percentile(ms, 95)), places=10)
        self.assertAlmostEqual(summary['mean_ms_per_section']['figure'], float(np.mean(ms)), places=10)
        expected_share = float(np.mean(ms <= 100.0))
        self.assertAlmostEqual(summary['share_sections_under_100ms']['figure'], expected_share, places=10)
        self.assertEqual(summary['peak_vram_mb'], 1450.5)
        self.assertLessEqual(summary['mean_ms_per_section']['ci_lo'], summary['mean_ms_per_section']['figure'])
        self.assertGreaterEqual(summary['mean_ms_per_section']['ci_hi'], summary['mean_ms_per_section']['figure'])


class TestMV95EndToEndPipelineAndParity(unittest.TestCase):
    def test_end_to_end_freeze_extract_evaluate_and_parity_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_fixture(root, seed=95, n_docs=10, dim_base=12, dim_large=16)
            out_dir = root / 'out_mv95'
            rec_path = root / 'prereg.json'

            common = dict(
                mv88_dir=fx['mv88_dir'],
                mv84_dir=fx['mv84_dir'],
                mv90_dir=fx['mv90_dir'],
                mv92_dir=fx['mv92_dir'],
                mb_base_dir=fx['mb_base_dir'],
                mb_large_dir=fx['mb_large_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out_dir,
                record_path=rec_path,
                expected_sha256=fx['expected_sha256'],
            )
            frontier.freeze(**common)
            vf = frontier.verify_freeze(**common)
            self.assertTrue(vf['ok'])

            # Synthetic hooks for Step 2 extract (zero torch / zero GPU)
            seen_folds_checked: list[int] = []

            def _fake_oof_extractor(corpus: dict, mv88_dir: Path, mb_base_dir: Path, device: str):
                # Confirm all 5 folds exist and return strictly OOF synthetic vectors
                seen_folds_checked.extend(sorted(set(corpus['fold_of_doc'].values())))
                vecs = g03._l2_normalize_rows(fx['synth_mv88_vecs']).astype(np.float32)
                return vecs, {'device': device, 'peak_vram_mb': 512.0, 'n_eval_sentences': len(corpus['eval_rows'])}

            def _fake_latency_bench(corpus: dict, mv88_dir: Path, mv84_dir: Path, mb_base_dir: Path, mb_large_dir: Path, device: str):
                n_sec = len(corpus['sections'])
                sec_docs = [s['doc'] for s in corpus['sections']]
                return {
                    'device': device,
                    'warmup_sections': frontier.LATENCY_WARMUP_SECTIONS,
                    'n_sections': n_sec,
                    'section_docs': sec_docs,
                    'configs': {
                        'mv88_base_k1': {'per_section_ms': [12.0] * n_sec, 'peak_vram_mb': 620.0},
                        'mv88_base_k3': {'per_section_ms': [34.0] * n_sec, 'peak_vram_mb': 1180.0},
                        'mv84_large_k1': {'per_section_ms': [28.0] * n_sec, 'peak_vram_mb': 1420.0},
                        'mv84_large_k3': {'per_section_ms': [82.0] * n_sec, 'peak_vram_mb': 2650.0},
                    },
                }

            ext_res = frontier.extract(
                **common,
                device='cpu',
                oof_extractor=_fake_oof_extractor,
                latency_benchmarker=_fake_latency_bench,
            )
            self.assertEqual(seen_folds_checked, [0, 1, 2, 3, 4])
            self.assertTrue((out_dir / 'mv88_oof_vectors.npz').is_file())
            self.assertTrue((out_dir / 'latency.json').is_file())
            self.assertEqual(ext_res['freeze_sha256'], vf['freeze_sha256'])

            ev_res = frontier.evaluate(**common, bootstrap_draws=30)
            self.assertTrue((out_dir / 'results.json').is_file())
            self.assertTrue(ev_res['parity_checks']['mv90_mv84_parity_ok'])
            self.assertTrue(ev_res['parity_checks']['mv92_bge_and_mv84_parity_ok'])
            self.assertLessEqual(ev_res['parity_checks']['mv90_max_abs_diff'], frontier.PARITY_ATOL)
            self.assertLessEqual(ev_res['parity_checks']['mv92_max_abs_diff'], frontier.PARITY_ATOL)

            # Part B same_doc_hits == 0 invariant
            for norm in ('raw', 'doc_centred'):
                self.assertEqual(ev_res['part_b_exemplar_retrieval']['mv88_oof_hidden'][norm]['task2']['same_doc_hits'], 0)

            # All 4 verdicts present
            self.assertEqual(
                set(ev_res['verdicts']),
                {
                    'base_triage_viability_verdict',
                    'base_exemplar_retrieval_verdict',
                    'live_latency_budget_verdict',
                    'recommended_fast_layer_verdict',
                },
            )
            self.assertEqual(ev_res['verdicts']['live_latency_budget_verdict'], 'both_k3_under_100ms')
            self.assertEqual(ev_res['verdicts']['recommended_fast_layer_verdict'], 'deploy_large_k3')

            # Verify safeguarded OOF temperature scaling (log(T) in [-3, 3], |g| <= 1e-12 at interior optima)
            for model_key in ('mv88', 'mv84'):
                ts_block = ev_res['part_a_g04_triage'][model_key]['k3_ensemble']['role']['temperature_scaling']
                role_temps = ts_block['fold_temperatures']
                role_grads = ts_block['fold_grad_norms']
                self.assertEqual(len(role_grads), 5)
                for t_val, g_val in zip(role_temps, role_grads):
                    u_val = math.log(t_val)
                    self.assertGreaterEqual(u_val, -3.0 - 1e-9)
                    self.assertLessEqual(u_val, 3.0 + 1e-9)
                    if -2.999 < u_val < 2.999:
                        self.assertLessEqual(abs(g_val), 1e-12)

            # Verify MV-92 parity check fails closed on 1e-9 drift
            mv92_obj = json.loads((fx['mv92_dir'] / 'results.json').read_text(encoding='utf-8'))
            mv92_drifted = json.loads(json.dumps(mv92_obj))
            mv92_drifted['arms']['bge_m3_indep']['doc_centred']['task2']['p_at_5']['figure'] += 1e-9
            with self.assertRaises(SystemExit):
                frontier._verify_mv92_parity(
                    ev_res['part_b_exemplar_retrieval']['bge_m3_indep']['doc_centred']['task1'],
                    ev_res['part_b_exemplar_retrieval']['bge_m3_indep']['doc_centred']['task2'],
                    ev_res['part_b_exemplar_retrieval']['mv84_oof_hidden']['raw']['task1'],
                    ev_res['part_b_exemplar_retrieval']['mv84_oof_hidden']['raw']['task2'],
                    mv92_drifted,
                )

            # Fail-closed parity check on 1e-9 drift in mv90/results.json
            mv90_res_path = fx['mv90_dir'] / 'results.json'
            mv90_obj = json.loads(mv90_res_path.read_text(encoding='utf-8'))
            mv90_obj['block1_visibility_audit']['role']['overall_err']['figure'] += 1e-9
            new_sha = _write_json(mv90_res_path, mv90_obj)
            # Re-freeze with the drifted mv90 hash so verify_freeze passes and parity check catches the drift
            fx['expected_sha256']['mv90']['results.json'] = new_sha
            out_dir2 = root / 'out_mv95_drift'
            rec_path2 = root / 'prereg_drift.json'
            common2 = dict(common, out=out_dir2, record_path=rec_path2, expected_sha256=fx['expected_sha256'])
            frontier.freeze(**common2)
            frontier.extract(
                **common2,
                device='cpu',
                oof_extractor=_fake_oof_extractor,
                latency_benchmarker=_fake_latency_bench,
            )
            with self.assertRaises(SystemExit):
                frontier.evaluate(**common2, bootstrap_draws=10)


if __name__ == '__main__':
    unittest.main()
