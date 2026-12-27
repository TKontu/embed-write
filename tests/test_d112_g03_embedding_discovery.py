"""Tests for MV-92: D-112 G-03 Late-Chunking, Per-Level Whitening & MV-84 OOF Representation Embedding Discovery."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import d112_g03_embedding_discovery as emb


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2).encode('utf-8')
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


def _build_synthetic_fixture(root: Path, *, n_docs: int = 10, dim: int = 12) -> dict:
    """Build a self-contained synthetic MV-92 upstream fixture (mv84, v3 units/vectors, local model dirs)."""
    mv84_dir = root / 'mv84'
    units_path = root / 'units' / 'units-sentence.jsonl'
    vectors_dir = root / 'vectors'
    bge_dir = root / 'models' / 'bge_m3'
    bge_st_dir = root / 'models' / 'bge_m3_st'
    minilm_dir = root / 'models' / 'minilm'
    mb_dir = root / 'models' / 'modernbert_large'
    mv33_dir = None

    roles = [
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
    marks = [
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

    sections_rows: list[dict] = []
    table_rows: list[dict] = []
    unit_rows: list[dict] = []

    for d_i in range(n_docs):
        doc_id = f'synth-doc-{d_i:02d}'
        fold = d_i % 5
        for sec_i in range(2):
            sec_id = f'sec-{sec_i}'
            paras = []
            s_idx = 0
            for p_i in range(2):
                frame = []
                for k in range(3):
                    text = f'Synthetic sentence {d_i} {sec_i} {p_i} {k} for role {(d_i + sec_i + p_i + k) % 9}.'
                    frame.append(text)
                    unit_rows.append({'doc_id': doc_id, 'text': text})
                    role = roles[(d_i + sec_i + p_i + k) % 9]
                    table_rows.append({
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': s_idx,
                        'fold': fold,
                        'use': 'main',
                        'counts': True,
                        'agreed_role': role,
                        'role': role,
                    })
                    s_idx += 1
                paras.append({'frame': frame})
            sections_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'paragraphs': paras,
            })

    sec_sha = _write_jsonl(mv84_dir / 'sections_compat.jsonl', sections_rows)
    tbl_sha = _write_jsonl(mv84_dir / 'table_compat.jsonl', table_rows)
    cfg_sha = _write_json(mv84_dir / 'config.json', {
        'encoder': {'kind': 'hf', 'model_dir': str(mb_dir), 'precision': 'bf16'},
        'input': {'max_tokens': 2048, 'include_heading_and_para_marks': False},
        'training': {'seeds': [84001, 84002, 84003]},
    })
    plan_sha = _write_json(mv84_dir / 'plan.json', {
        'row': 'MV-58',
        'roles': roles,
        'marks': marks,
        'active_heads': ['role', *marks],
        'folds': 5,
        'files_sha256': {
            'table': tbl_sha,
            'sections': sec_sha,
            'config': cfg_sha,
        },
        'counts': {
            'documents': n_docs,
            'sections': len(sections_rows),
            'eval_sentences': len(table_rows),
        },
    })
    frz84_sha = _write_json(mv84_dir / 'freeze.json', {'row': 'MV-84', 'gate': 'd112_pooled_5x_large_rehearsal'})
    smap_sha = _write_json(mv84_dir / 'slice_map.json', {'n_eval_sentences': len(table_rows)})

    mv84_sha = {
        'freeze.json': frz84_sha,
        'plan.json': plan_sha,
        'config.json': cfg_sha,
        'sections_compat.jsonl': sec_sha,
        'table_compat.jsonl': tbl_sha,
        'slice_map.json': smap_sha,
    }
    for f in range(5):
        for seed in (84001, 84002, 84003):
            st_rel = f'fold-{f}/shared-s{seed}.safetensors'
            js_rel = f'fold-{f}/shared-s{seed}.json'
            mv84_sha[st_rel] = _write_bytes(mv84_dir / st_rel, f'dummy-st-{f}-{seed}'.encode('utf-8'))
            mv84_sha[js_rel] = _write_json(mv84_dir / js_rel, {'fold': f, 'seed': seed, 'usable': True})

    units_sha = _write_jsonl(units_path, unit_rows)
    rng = np.random.default_rng(12345)
    vecs = rng.normal(size=(len(unit_rows), dim)).astype(np.float32)
    vectors_dir.mkdir(parents=True, exist_ok=True)
    np.save(vectors_dir / 'vectors-sentence.npy', vecs)
    vec_npy_sha = _sha256_bytes((vectors_dir / 'vectors-sentence.npy').read_bytes())
    vec_json_sha = _write_json(vectors_dir / 'vectors-sentence.json', {
        'units_sha256': units_sha,
        'vectors_sha256': vec_npy_sha,
        'done': len(unit_rows),
    })

    bge_sha = {
        name: _write_bytes(bge_dir / name, f'bge-{name}'.encode('utf-8'))
        for name in emb.BGE_M3_FILES
    }
    bge_st_sha = {
        'model.safetensors': _write_bytes(bge_st_dir / 'model.safetensors', b'bge-safetensors'),
    }
    minilm_sha = {
        name: _write_bytes(minilm_dir / name, f'minilm-{name}'.encode('utf-8'))
        for name in emb.MINILM_FILES
    }
    mb_sha = {
        name: _write_bytes(mb_dir / name, f'mb-{name}'.encode('utf-8'))
        for name in emb.MODERNBERT_LARGE_FILES
    }

    expected_sha = {
        'mv84': mv84_sha,
        'v3_units': {'units-sentence.jsonl': units_sha},
        'v3_vectors': {
            'vectors-sentence.npy': vec_npy_sha,
            'vectors-sentence.json': vec_json_sha,
        },
        'bge_m3': bge_sha,
        'bge_m3_safetensors': bge_st_sha,
        'minilm': minilm_sha,
        'modernbert_large': mb_sha,
    }
    return {
        'mv84_dir': mv84_dir,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'bge_dir': bge_dir,
        'bge_st_dir': bge_st_dir,
        'minilm_dir': minilm_dir,
        'mb_dir': mb_dir,
        'mv33_dir': mv33_dir,
        'expected_sha': expected_sha,
        'roles': roles,
        'n_sents': len(table_rows),
        'n_docs': n_docs,
    }


class TestStep1BlindnessAndFreeze(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_torch_and_label_reads(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root)
            out = root / 'out'
            rec = root / 'prereg.json'

            # Corrupt role values in table_compat? No, hash is checked; instead assert np.load & torch are never called.
            had_torch = 'torch' in sys.modules
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                res = emb.freeze(
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    bge_dir=fx['bge_dir'],
                    bge_st_dir=fx['bge_st_dir'],
                    minilm_dir=fx['minilm_dir'],
                    mb_dir=fx['mb_dir'],
                    mv33_dir=fx['mv33_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=fx['expected_sha'],
                )

            if not had_torch:
                self.assertNotIn('torch', sys.modules)
            repo_root = Path(__file__).resolve().parent.parent
            code = (
                "import sys, experiments.d112_g03_embedding_discovery; "
                "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
                "assert not bad, f'I9 violation: {bad}'"
            )
            proc = subprocess.run(
                [sys.executable, '-c', code],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f'stderr={proc.stderr!r} stdout={proc.stdout!r}')
            self.assertEqual(res['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertFalse(res['step2_run'])
            self.assertFalse(res['vectors_npy_loaded'])
            self.assertFalse(res['labels_inspected'])
            self.assertEqual(res['gpu_runs'], 0)
            self.assertEqual(res['cloud_spend_usd'], 0.0)

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in verify-freeze')):
                vf = emb.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    bge_dir=fx['bge_dir'],
                    bge_st_dir=fx['bge_st_dir'],
                    minilm_dir=fx['minilm_dir'],
                    mb_dir=fx['mb_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha'],
                )
            self.assertTrue(vf['ok'])

    def test_verify_freeze_and_evaluate_fail_closed_on_mutations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root)
            out = root / 'out'
            rec = root / 'prereg.json'

            emb.freeze(
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                bge_dir=fx['bge_dir'],
                bge_st_dir=fx['bge_st_dir'],
                minilm_dir=fx['minilm_dir'],
                mb_dir=fx['mb_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha'],
            )

            # 1. Mutate a model file -> verify_freeze must fail closed
            orig_bge = (fx['bge_dir'] / 'config.json').read_bytes()
            (fx['bge_dir'] / 'config.json').write_bytes(orig_bge + b' ')
            with self.assertRaises(SystemExit):
                emb.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    bge_dir=fx['bge_dir'],
                    bge_st_dir=fx['bge_st_dir'],
                    minilm_dir=fx['minilm_dir'],
                    mb_dir=fx['mb_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha'],
                )
            (fx['bge_dir'] / 'config.json').write_bytes(orig_bge)

            # 2. Mutate preregistration record -> verify_freeze must fail closed
            orig_rec = rec.read_bytes()
            rec.write_bytes(orig_rec + b'\n')
            with self.assertRaises(SystemExit):
                emb.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    bge_dir=fx['bge_dir'],
                    bge_st_dir=fx['bge_st_dir'],
                    minilm_dir=fx['minilm_dir'],
                    mb_dir=fx['mb_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha'],
                )
            rec.write_bytes(orig_rec)

            # 3. Mutate code_sha256 inside freeze.json -> verify_freeze, embed, evaluate must fail closed
            frz = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
            frz['code_sha256']['d112_g03_embedding_discovery.py'] = '0' * 64
            (out / 'freeze.json').write_text(json.dumps(frz), encoding='utf-8')
            for fn in (emb.verify_freeze, emb.embed, emb.evaluate):
                with self.assertRaises(SystemExit):
                    fn(
                        out=out,
                        mv84_dir=fx['mv84_dir'],
                        units_path=fx['units_path'],
                        vectors_dir=fx['vectors_dir'],
                        bge_dir=fx['bge_dir'],
                        bge_st_dir=fx['bge_st_dir'],
                        minilm_dir=fx['minilm_dir'],
                        mb_dir=fx['mb_dir'],
                        mv33_dir=fx['mv33_dir'],
                        record_path=rec,
                        expected_sha256=fx['expected_sha'],
                    )


class TestLateChunkingAndNormalizations(unittest.TestCase):
    def test_late_chunking_span_pooling_and_boundary_fallback(self):
        sents = ['Alpha beta.', 'Gamma.', '']
        joined, spans = emb.build_section_text_and_spans(sents)
        self.assertEqual(joined, 'Alpha beta. Gamma. ')
        self.assertEqual(spans[0], (0, 11))
        self.assertEqual(spans[1], (12, 18))
        self.assertEqual(spans[2], (19, 19))

        # Stub tokens: [CLS]=(0,0), 'Alpha'=(0,5), 'beta.'=(6,11), 'Gamma.'=(12,18), [SEP]=(0,0)
        offsets = [(0, 0), (0, 5), (6, 11), (12, 18), (0, 0)]
        hidden = np.array([
            [10.0, 10.0, 10.0],  # CLS (ignored)
            [3.0, 0.0, 0.0],     # Alpha
            [0.0, 4.0, 0.0],     # beta.
            [0.0, 0.0, 5.0],     # Gamma.
            [9.0, 9.0, 9.0],     # SEP (ignored)
        ], dtype=np.float64)

        pooled = emb.pool_late_chunked_spans(hidden, offsets, spans)
        self.assertEqual(pooled.shape, (3, 3))
        # Sentence 0 = mean([3,0,0], [0,4,0]) = [1.5, 2.0, 0.0] -> L2 norm = [0.6, 0.8, 0.0]
        np.testing.assert_allclose(pooled[0], [0.6, 0.8, 0.0], atol=1e-12)
        # Sentence 1 = [0, 0, 5] -> L2 norm = [0, 0, 1]
        np.testing.assert_allclose(pooled[1], [0.0, 0.0, 1.0], atol=1e-12)
        # Sentence 2 = empty span at 19 -> nearest non-special token is 'Gamma.' (12,18) -> [0, 0, 1]
        np.testing.assert_allclose(pooled[2], [0.0, 0.0, 1.0], atol=1e-12)

    def test_raw_doc_centred_and_strictly_oof_zca_whitening_zero_leakage(self):
        rng = np.random.default_rng(77)
        n = 100
        d = 8
        X = rng.normal(size=(n, d))
        docs = [f'doc-{i // 10}' for i in range(n)]
        folds = np.array([(i // 10) % 5 for i in range(n)], dtype=np.int64)

        raw = emb.normalize_raw(X)
        np.testing.assert_allclose(np.linalg.norm(raw, axis=1), np.ones(n), atol=1e-12)

        doc_c = emb.normalize_doc_centred(X, docs)
        np.testing.assert_allclose(np.linalg.norm(doc_c, axis=1), np.ones(n), atol=1e-12)
        # Verify doc mean subtraction before L2 norm
        d0_mask = np.array([doc == 'doc-0' for doc in docs])
        d0_centered = X[d0_mask] - X[d0_mask].mean(axis=0, keepdims=True)
        d0_expected = d0_centered / np.linalg.norm(d0_centered, axis=1, keepdims=True)
        np.testing.assert_allclose(doc_c[d0_mask], d0_expected, atol=1e-12)

        zca_1, transforms_1 = emb.normalize_oof_zca_whitened(X, folds, eps=1e-2, return_transforms=True)
        np.testing.assert_allclose(np.linalg.norm(zca_1, axis=1), np.ones(n), atol=1e-12)

        # Zero leakage test: wildly perturb held-out fold 0 and verify fold 0's fitted (mu_0, W_0) is bit-identical!
        X_mut = X.copy()
        X_mut[folds == 0] += 500.0
        _, transforms_2 = emb.normalize_oof_zca_whitened(X_mut, folds, eps=1e-2, return_transforms=True)
        np.testing.assert_array_equal(transforms_1[0][0], transforms_2[0][0])
        np.testing.assert_array_equal(transforms_1[0][1], transforms_2[0][1])


class TestBenchmarkTasks(unittest.TestCase):
    def _make_clustered_data(self):
        rng = np.random.default_rng(2026)
        n_docs = 15
        n_classes = 9
        d = 12
        # Class prototypes
        protos = rng.normal(size=(n_classes, d))
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)

        X_list = []
        y_list = []
        docs = []
        folds = []
        for d_i in range(n_docs):
            doc_id = f'd{d_i:02d}'
            fold = d_i % 5
            for c in range(n_classes):
                for _ in range(2):
                    v = protos[c] + 0.25 * rng.normal(size=d)
                    v /= np.linalg.norm(v)
                    X_list.append(v)
                    y_list.append(c)
                    docs.append(doc_id)
                    folds.append(fold)
        return (
            np.asarray(X_list, dtype=np.float64),
            np.asarray(y_list, dtype=np.int64),
            docs,
            np.asarray(folds, dtype=np.int64),
        )

    def test_task1_oof_multinomial_logistic_converges_and_scores_high(self):
        X, y, docs, folds = self._make_clustered_data()
        res = emb.evaluate_task1_classification(
            X, y, docs, folds, n_classes=9, l2_lambda=1.0, bootstrap_draws=50, bootstrap_seed=92100,
        )
        self.assertLessEqual(res['max_grad_inf'], 1e-10)
        self.assertGreater(res['macro_f1']['figure'], 0.85)
        self.assertGreater(res['cohen_kappa']['figure'], 0.85)
        self.assertEqual(res['n_eval'], len(y))
        self.assertEqual(len(res['oof_preds']), len(y))

    def test_task1_lbfgs_fails_closed_on_non_convergence(self):
        X, y, docs, folds = self._make_clustered_data()
        with self.assertRaises(SystemExit) as ctx:
            emb.evaluate_task1_classification(
                X, y, docs, folds, n_classes=9, l2_lambda=1.0,
                grad_tol=1e-10, max_iter=1, bootstrap_draws=10, bootstrap_seed=92100,
            )
        self.assertIn('failed to converge', str(ctx.exception))

    def test_task2_cross_doc_retrieval_strictly_excludes_same_document(self):
        # Construct adversarial case where every doc has identical vectors to itself (cos=1.0)
        # with the SAME role, while cross-doc vectors have OPPOSITE role -> if same-doc were allowed,
        # P@1 would be 1.0; strictly excluding same-doc MUST yield P@1 == 0.0 and 0 same-doc hits!
        X = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.99, 0.14],
            [0.99, 0.14],
        ], dtype=np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        docs = ['docA', 'docA', 'docB', 'docB']

        res = emb.evaluate_task2_retrieval(
            X, y, docs, bootstrap_draws=20, bootstrap_seed=92200,
        )
        self.assertEqual(res['same_doc_hits'], 0)
        self.assertAlmostEqual(res['p_at_1']['figure'], 0.0, places=12)
        self.assertAlmostEqual(res['p_at_5']['figure'], 0.0, places=12)
        self.assertAlmostEqual(res['mrr']['figure'], 0.0, places=12)

        # Also check on well-separated cross-doc clusters
        Xc, yc, docsc, _ = self._make_clustered_data()
        res_c = emb.evaluate_task2_retrieval(Xc, yc, docsc, bootstrap_draws=30, bootstrap_seed=92200)
        self.assertEqual(res_c['same_doc_hits'], 0)
        self.assertGreater(res_c['p_at_1']['figure'], 0.85)
        self.assertGreater(res_c['p_at_5']['figure'], 0.80)
        self.assertGreater(res_c['mrr']['figure'], 0.85)

    def test_task3_placement_task_a_and_task_b(self):
        # Two paragraphs per section with orthogonal centroids -> home_pair_acc = 1.0, intruder_auc = 1.0
        vecs = {}
        eligible_sections = []
        idx = 0
        all_docs = [f'doc-{d}' for d in range(5)]
        for d_i, doc in enumerate(all_docs):
            paras = {}
            for p_i in range(2):
                recs = []
                base = np.zeros(4, dtype=np.float64)
                base[p_i] = 1.0
                for _ in range(3):
                    vecs[idx] = base.copy()
                    recs.append({'sent_idx': idx, 'fold': d_i})
                    idx += 1
                paras[p_i] = recs
            eligible_sections.append(((doc, 'sec-0'), paras))

        res = emb.evaluate_task3_placement(
            eligible_sections,
            all_docs,
            vecs,
            bootstrap_draws=30,
            boot_seed=92300,
            intruder_seed=92301,
            intruder_boot_seed=92302,
        )
        self.assertAlmostEqual(res['home_pair_acc']['figure'], 1.0, places=12)
        self.assertAlmostEqual(res['home_top1_acc']['figure'], 1.0, places=12)
        self.assertAlmostEqual(res['intruder_auc']['figure'], 1.0, places=12)
        self.assertAlmostEqual(res['intruder_top1']['figure'], 1.0, places=12)

    def test_task4_oof_pca_zero_leakage_and_latency_bar(self):
        rng = np.random.default_rng(99)
        X = rng.normal(size=(50, 16))
        folds = np.array([i % 5 for i in range(50)], dtype=np.int64)

        Z1, pca_1 = emb.project_oof_pca(X, folds, target_dim=4, return_transforms=True)
        self.assertEqual(Z1.shape, (50, 4))
        np.testing.assert_allclose(np.linalg.norm(Z1, axis=1), np.ones(50), atol=1e-12)

        # Mutate fold 2 -> fold 2's PCA basis must be unchanged
        X_mut = X.copy()
        X_mut[folds == 2] += 1000.0
        _, pca_2 = emb.project_oof_pca(X_mut, folds, target_dim=4, return_transforms=True)
        np.testing.assert_array_equal(pca_1[2][0], pca_2[2][0])
        np.testing.assert_array_equal(pca_1[2][1], pca_2[2][1])

        # Latency formula & < 2.0 s bar
        s_per_1k = emb.latency_seconds_per_1k_words(elapsed_seconds=3.0, total_words=2000)
        self.assertAlmostEqual(s_per_1k, 1.5, places=12)
        self.assertLess(s_per_1k, emb.LATENCY_COLD_BAR_S_PER_1K)


class TestExhaustiveVerdicts(unittest.TestCase):
    def test_all_five_verdicts_every_branch(self):
        # 1. late_chunking_verdict
        v_lc_beat = emb.evaluate_verdicts(
            late_delta_cls_f1_ci_lo=0.01,
            late_delta_cls_f1_ci_hi=0.05,
            late_delta_ret_p5_ci_lo=0.02,
            late_delta_ret_p5_ci_hi=0.06,
            white_delta_ret_p5_ci_lo=0.01,
            white_delta_ret_p5_ci_hi=0.03,
            white_delta_place_acc_ci_lo=-0.005,
            white_delta_place_acc_ci_hi=0.01,
            oof_delta_ret_p5_ci_lo=0.02,
            oof_delta_ret_mrr_ci_lo=0.03,
            place_best_delta_acc_ci_lo=0.01,
            winner_cold_s_per_1k_words=1.25,
        )
        self.assertEqual(v_lc_beat['late_chunking_verdict'], 'late_chunking_beats_independent')
        self.assertEqual(v_lc_beat['whitening_verdict'], 'whitening_helps_broadly')
        self.assertEqual(v_lc_beat['oof_representation_retrieval_verdict'], 'mv84_oof_beats_frozen_for_exemplars')
        self.assertEqual(v_lc_beat['placement_embedding_verdict'], 'new_arm_beats_bge_m3_indep_on_placement')
        self.assertEqual(v_lc_beat['latency_bar_verdict'], 'winning_arm_clears_2s_cold_bar')

        # 2. Hurt / fail branches
        v_hurt = emb.evaluate_verdicts(
            late_delta_cls_f1_ci_lo=-0.05,
            late_delta_cls_f1_ci_hi=-0.01,
            late_delta_ret_p5_ci_lo=-0.01,
            late_delta_ret_p5_ci_hi=0.02,
            white_delta_ret_p5_ci_lo=-0.05,
            white_delta_ret_p5_ci_hi=-0.01,
            white_delta_place_acc_ci_lo=-0.04,
            white_delta_place_acc_ci_hi=-0.01,
            oof_delta_ret_p5_ci_lo=0.02,
            oof_delta_ret_mrr_ci_lo=-0.01,
            place_best_delta_acc_ci_lo=0.0,
            winner_cold_s_per_1k_words=2.0,
        )
        self.assertEqual(v_hurt['late_chunking_verdict'], 'late_chunking_hurts_vs_independent')
        self.assertEqual(v_hurt['whitening_verdict'], 'whitening_hurts')
        self.assertEqual(v_hurt['oof_representation_retrieval_verdict'], 'frozen_bge_matches_or_beats_mv84_oof')
        self.assertEqual(v_hurt['placement_embedding_verdict'], 'bge_m3_indep_remains_best_on_placement')
        self.assertEqual(v_hurt['latency_bar_verdict'], 'winning_arm_exceeds_2s_cold_bar')

        # 3. Mixed / marginal branches + None/NaN guard
        v_mixed = emb.evaluate_verdicts(
            late_delta_cls_f1_ci_lo=-0.01,
            late_delta_cls_f1_ci_hi=0.02,
            late_delta_ret_p5_ci_lo=0.01,
            late_delta_ret_p5_ci_hi=0.04,
            white_delta_ret_p5_ci_lo=0.01,
            white_delta_ret_p5_ci_hi=0.03,
            white_delta_place_acc_ci_lo=-0.02,
            white_delta_place_acc_ci_hi=0.01,
            oof_delta_ret_p5_ci_lo=None,
            oof_delta_ret_mrr_ci_lo=float('nan'),
            place_best_delta_acc_ci_lo=None,
            winner_cold_s_per_1k_words=None,
        )
        self.assertEqual(v_mixed['late_chunking_verdict'], 'late_chunking_mixed_or_marginal')
        self.assertEqual(v_mixed['whitening_verdict'], 'whitening_mixed_or_marginal')
        self.assertEqual(v_mixed['oof_representation_retrieval_verdict'], 'frozen_bge_matches_or_beats_mv84_oof')
        self.assertEqual(v_mixed['placement_embedding_verdict'], 'bge_m3_indep_remains_best_on_placement')
        self.assertEqual(v_mixed['latency_bar_verdict'], 'winning_arm_exceeds_2s_cold_bar')


class TestSyntheticEvaluateEndToEnd(unittest.TestCase):
    def test_evaluate_end_to_end_on_synthetic_vectors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10, dim=12)
            out = root / 'out'
            rec = root / 'prereg.json'

            frz_res = emb.freeze(
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                bge_dir=fx['bge_dir'],
                bge_st_dir=fx['bge_st_dir'],
                minilm_dir=fx['minilm_dir'],
                mb_dir=fx['mb_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha'],
            )

            # Write synthetic vectors.npz and timings.json (no GPU/torch needed)
            rng = np.random.default_rng(313)
            n = fx['n_sents']
            vec_path = out / 'vectors.npz'
            np.savez(
                vec_path,
                bge_m3_indep=rng.normal(size=(n, 12)).astype(np.float32),
                bge_m3_late=rng.normal(size=(n, 12)).astype(np.float32),
                minilm_indep=rng.normal(size=(n, 8)).astype(np.float32),
                modernbert_large_late=rng.normal(size=(n, 12)).astype(np.float32),
                mv84_oof_hidden=rng.normal(size=(n, 12)).astype(np.float32),
            )
            vec_sha = _sha256_bytes(vec_path.read_bytes())
            _write_json(out / 'timings.json', {
                'row': emb.ROW,
                'gate': emb.GATE,
                'device': 'cpu',
                'freeze_sha256': frz_res['freeze_sha256'],
                'vectors_npz_sha256': vec_sha,
                'n_eval_sentences': n,
                'total_context_words': 500,
                'arms': {
                    'bge_m3_indep': {'cold_s_per_1k_words': None, 'warm_s_per_1k_words': None, 'peak_vram_mb': 0.0},
                    'bge_m3_late': {'cold_s_per_1k_words': 1.2, 'warm_s_per_1k_words': 0.4, 'peak_vram_mb': 1024.0},
                    'minilm_indep': {'cold_s_per_1k_words': 0.5, 'warm_s_per_1k_words': 0.1, 'peak_vram_mb': 256.0},
                    'modernbert_large_late': {'cold_s_per_1k_words': 1.5, 'warm_s_per_1k_words': 0.6, 'peak_vram_mb': 2048.0},
                    'mv84_oof_hidden': {'cold_s_per_1k_words': 3.0, 'warm_s_per_1k_words': 0.6, 'peak_vram_mb': 2048.0},
                },
            })

            res = emb.evaluate(
                out=out,
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                bge_dir=fx['bge_dir'],
                bge_st_dir=fx['bge_st_dir'],
                minilm_dir=fx['minilm_dir'],
                mb_dir=fx['mb_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=rec,
                expected_sha256=fx['expected_sha'],
                bootstrap_draws=20,
            )
            self.assertEqual(set(res['arms'].keys()), set(emb.ARMS))
            self.assertEqual(len(res['verdicts']), 5)
            self.assertEqual(res['verdicts']['latency_bar_verdict'], 'winning_arm_clears_2s_cold_bar')
            self.assertTrue((out / 'results.json').is_file())

    def test_placement_verdict_excludes_bge_m3_indep_all_normalizations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10, dim=12)
            out = root / 'out'
            rec = root / 'prereg.json'

            frz_res = emb.freeze(
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                bge_dir=fx['bge_dir'],
                bge_st_dir=fx['bge_st_dir'],
                minilm_dir=fx['minilm_dir'],
                mb_dir=fx['mb_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha'],
            )

            # Construct bge_m3_indep where raw has perfect paragraph separation (1.0)
            # while doc_centred is weaker, and all 4 non-baseline arms are random noise.
            rng = np.random.default_rng(777)
            n = fx['n_sents']
            bge_indep = np.zeros((n, 12), dtype=np.float32)
            for i in range(n):
                para_in_sec = (i // 3) % 2
                # Distinct scale + direction per paragraph so raw is perfect, doc_centred slightly noisier
                base = np.zeros(12, dtype=np.float32)
                base[para_in_sec] = 10.0
                base[2 + (i % 10)] = 0.05
                bge_indep[i] = base

            vec_path = out / 'vectors.npz'
            np.savez(
                vec_path,
                bge_m3_indep=bge_indep,
                bge_m3_late=rng.normal(size=(n, 12)).astype(np.float32),
                minilm_indep=rng.normal(size=(n, 8)).astype(np.float32),
                modernbert_large_late=rng.normal(size=(n, 12)).astype(np.float32),
                mv84_oof_hidden=rng.normal(size=(n, 12)).astype(np.float32),
            )
            vec_sha = _sha256_bytes(vec_path.read_bytes())
            _write_json(out / 'timings.json', {
                'row': emb.ROW,
                'gate': emb.GATE,
                'device': 'cpu',
                'freeze_sha256': frz_res['freeze_sha256'],
                'vectors_npz_sha256': vec_sha,
                'n_eval_sentences': n,
                'total_context_words': 500,
                'arms': {
                    'bge_m3_indep': {'cold_s_per_1k_words': None, 'warm_s_per_1k_words': None, 'peak_vram_mb': 0.0},
                    'bge_m3_late': {'cold_s_per_1k_words': 1.2, 'warm_s_per_1k_words': 0.4, 'peak_vram_mb': 1024.0},
                    'minilm_indep': {'cold_s_per_1k_words': 0.5, 'warm_s_per_1k_words': 0.1, 'peak_vram_mb': 256.0},
                    'modernbert_large_late': {'cold_s_per_1k_words': 1.5, 'warm_s_per_1k_words': 0.6, 'peak_vram_mb': 2048.0},
                    'mv84_oof_hidden': {'cold_s_per_1k_words': 3.0, 'warm_s_per_1k_words': 0.6, 'peak_vram_mb': 2048.0},
                },
            })

            res = emb.evaluate(
                out=out,
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                bge_dir=fx['bge_dir'],
                bge_st_dir=fx['bge_st_dir'],
                minilm_dir=fx['minilm_dir'],
                mb_dir=fx['mb_dir'],
                mv33_dir=fx['mv33_dir'],
                record_path=rec,
                expected_sha256=fx['expected_sha'],
                bootstrap_draws=20,
            )
            self.assertNotEqual(res['best_non_baseline_placement_arm']['arm'], 'bge_m3_indep')
            self.assertEqual(
                res['verdicts']['placement_embedding_verdict'],
                'bge_m3_indep_remains_best_on_placement',
            )

    def test_verify_freeze_cross_checks_prereg_spec_and_evaluate_rejects_nan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10, dim=12)
            out = root / 'out'
            rec = root / 'prereg.json'

            frz_res = emb.freeze(
                mv84_dir=fx['mv84_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                bge_dir=fx['bge_dir'],
                bge_st_dir=fx['bge_st_dir'],
                minilm_dir=fx['minilm_dir'],
                mb_dir=fx['mb_dir'],
                mv33_dir=fx['mv33_dir'],
                out=out,
                record_path=rec,
                expected_sha256=fx['expected_sha'],
            )

            # Mutate seeds inside prereg.json (with canonical formatting) -> verify_freeze must fail closed
            orig_rec_bytes = rec.read_bytes()
            rec_obj = json.loads(orig_rec_bytes.decode('utf-8'))
            rec_obj['seeds']['task1_boot'] = 99999
            rec.write_bytes((json.dumps(rec_obj, indent=2) + '\n').encode('utf-8'))
            with self.assertRaises(SystemExit):
                emb.verify_freeze(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    bge_dir=fx['bge_dir'],
                    bge_st_dir=fx['bge_st_dir'],
                    minilm_dir=fx['minilm_dir'],
                    mb_dir=fx['mb_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha'],
                )
            rec.write_bytes(orig_rec_bytes)

            # Write NaN into vectors.npz -> evaluate must fail closed
            rng = np.random.default_rng(101)
            n = fx['n_sents']
            bad = rng.normal(size=(n, 12)).astype(np.float32)
            bad[0, 0] = np.nan
            vec_path = out / 'vectors.npz'
            np.savez(
                vec_path,
                bge_m3_indep=bad,
                bge_m3_late=rng.normal(size=(n, 12)).astype(np.float32),
                minilm_indep=rng.normal(size=(n, 8)).astype(np.float32),
                modernbert_large_late=rng.normal(size=(n, 12)).astype(np.float32),
                mv84_oof_hidden=rng.normal(size=(n, 12)).astype(np.float32),
            )
            vec_sha = _sha256_bytes(vec_path.read_bytes())
            _write_json(out / 'timings.json', {
                'row': emb.ROW,
                'gate': emb.GATE,
                'device': 'cpu',
                'freeze_sha256': frz_res['freeze_sha256'],
                'vectors_npz_sha256': vec_sha,
                'n_eval_sentences': n,
                'total_context_words': 500,
                'arms': {},
            })
            with self.assertRaises(SystemExit) as ctx:
                emb.evaluate(
                    out=out,
                    mv84_dir=fx['mv84_dir'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    bge_dir=fx['bge_dir'],
                    bge_st_dir=fx['bge_st_dir'],
                    minilm_dir=fx['minilm_dir'],
                    mb_dir=fx['mb_dir'],
                    mv33_dir=fx['mv33_dir'],
                    record_path=rec,
                    expected_sha256=fx['expected_sha'],
                    bootstrap_draws=10,
                )
            self.assertIn('non-finite', str(ctx.exception))


class TestOfflineGuardsAndEmbedHelpers(unittest.TestCase):
    def test_offline_env_and_use_kernels_guards_all_four_arms(self):
        # 1. Step 2 embed command must include USE_HUB_KERNELS=NO, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1
        cmds = emb._step2_commands(Path('/tmp/mv92-test'), Path('experiments/preregistration/d112_g03_embedding_discovery.json'))
        self.assertIn('USE_HUB_KERNELS=NO', cmds['embed'])
        self.assertIn('HF_HUB_OFFLINE=1', cmds['embed'])
        self.assertIn('TRANSFORMERS_OFFLINE=1', cmds['embed'])

        # 2. _validate_loaded_hf_model fail-closed checks
        ok_model = types.SimpleNamespace(use_kernels=False)
        emb._validate_loaded_hf_model(ok_model, {'missing_keys': [], 'mismatched_keys': []}, 'arm')
        with self.assertRaises(SystemExit):
            emb._validate_loaded_hf_model(ok_model, {'missing_keys': ['w'], 'mismatched_keys': []}, 'arm')
        with self.assertRaises(SystemExit):
            emb._validate_loaded_hf_model(ok_model, {'missing_keys': [], 'mismatched_keys': ['w']}, 'arm')
        with self.assertRaises(SystemExit):
            emb._validate_loaded_hf_model(types.SimpleNamespace(use_kernels=True), {'missing_keys': [], 'mismatched_keys': []}, 'arm')

        # 3. Stub torch/transformers/tokenizers/safetensors (zero real torch required) and exercise all 4 _embed_* helpers
        class _FakeTensor:
            def __init__(self, arr: np.ndarray):
                self._arr = np.asarray(arr)

            def to(self, _dev):
                return self

            def float(self):
                return _FakeTensor(self._arr.astype(np.float32))

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

            def tolist(self):
                return self._arr.tolist()

            def unsqueeze(self, axis):
                return _FakeTensor(np.expand_dims(self._arr, axis=axis))

            def sum(self, dim=None):
                return _FakeTensor(self._arr.sum(axis=dim))

            def clamp(self, min=None):
                return _FakeTensor(np.maximum(self._arr, min))

            def __mul__(self, other):
                o = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr * o)

            def __truediv__(self, other):
                o = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self._arr / o)

            def __getitem__(self, item):
                idx = item._arr if isinstance(item, _FakeTensor) else item
                return _FakeTensor(self._arr[idx])

            @property
            def shape(self):
                return self._arr.shape

        class _NoOpCtx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_torch = types.ModuleType('torch')
        fake_torch.long = np.int64
        fake_torch.bfloat16 = 'bf16'
        fake_torch.inference_mode = lambda: _NoOpCtx()
        fake_torch.autocast = lambda *a, **kw: _NoOpCtx()
        fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(np.asarray(data, dtype=np.int64))

        recorded_calls: list[tuple[dict, dict]] = []

        class _FakeModel:
            def __init__(self, hidden_size: int = 4, use_kernels: bool = False):
                self.config = types.SimpleNamespace(hidden_size=hidden_size)
                self.use_kernels = use_kernels

            def to(self, _dev):
                return self

            def eval(self):
                return self

            def load_state_dict(self, _state, strict=True):
                return None

            def __call__(self, input_ids=None, attention_mask=None):
                b, t = input_ids.shape
                arr = np.ones((b, t, self.config.hidden_size), dtype=np.float32)
                return types.SimpleNamespace(last_hidden_state=_FakeTensor(arr))

        class _FakeAutoModel:
            @staticmethod
            def from_pretrained(path, **kwargs):
                env_snap = {
                    'HF_HUB_OFFLINE': os.environ.get('HF_HUB_OFFLINE'),
                    'TRANSFORMERS_OFFLINE': os.environ.get('TRANSFORMERS_OFFLINE'),
                    'USE_HUB_KERNELS': os.environ.get('USE_HUB_KERNELS'),
                }
                recorded_calls.append((env_snap, dict(kwargs)))
                return _FakeModel(hidden_size=4, use_kernels=False), {'missing_keys': [], 'mismatched_keys': []}

        class _FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(range(max(1, len(text.split()))))

            def __call__(self, texts, **kwargs):
                if isinstance(texts, str):
                    n_toks = max(2, len(texts.split()))
                    offsets = [[0, max(1, len(texts))] for _ in range(n_toks)]
                    return {
                        'input_ids': _FakeTensor(np.ones((1, n_toks), dtype=np.int64)),
                        'attention_mask': _FakeTensor(np.ones((1, n_toks), dtype=np.int64)),
                        'offset_mapping': _FakeTensor(np.array([offsets], dtype=np.int64)),
                    }
                b = len(texts)
                return {
                    'input_ids': _FakeTensor(np.ones((b, 4), dtype=np.int64)),
                    'attention_mask': _FakeTensor(np.ones((b, 4), dtype=np.int64)),
                }

        class _FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(path, **kwargs):
                return _FakeTokenizer()

        fake_transformers = types.ModuleType('transformers')
        fake_transformers.AutoModel = _FakeAutoModel
        fake_transformers.AutoTokenizer = _FakeAutoTokenizer

        fake_tokenizers = types.ModuleType('tokenizers')
        fake_tokenizers.Tokenizer = types.SimpleNamespace(from_file=lambda _p: object())

        fake_st = types.ModuleType('safetensors')
        fake_st_torch = types.ModuleType('safetensors.torch')
        fake_st_torch.load_file = lambda _p, device='cpu': {'encoder.w': _FakeTensor(np.ones((2, 2)))}

        corpus = {
            'sections': [
                {
                    'doc': 'd0',
                    'section': 's0',
                    'paragraphs': [{'frame': ['Hello world.', 'Second sentence.']}],
                    'sentences': ['Hello world.', 'Second sentence.'],
                    'sent_to_para': [0, 0],
                },
            ],
            'eval_rows': [
                {'sent_idx': 0, 'doc': 'd0', 'section': 's0', 'sentence': 0, 'para': 0, 'fold': 0, 'text': 'Hello world.'},
                {'sent_idx': 1, 'doc': 'd0', 'section': 's0', 'sentence': 1, 'para': 0, 'fold': 0, 'text': 'Second sentence.'},
            ],
            'key_to_eval_idx': {('d0', 's0', 0): 0, ('d0', 's0', 1): 1},
            'fold_of_doc': {'d0': 0},
            'total_words': 4,
        }

        def _fake_tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer=None):
            return [{'ids': [1, 2, 3, 4, 5], 'marks': [2, 4], 'local_span': (0, 2)}]

        with (
            mock.patch.dict(os.environ, {'HF_HUB_OFFLINE': '0', 'TRANSFORMERS_OFFLINE': '0', 'USE_HUB_KERNELS': 'YES'}, clear=False),
            mock.patch.dict(sys.modules, {
                'torch': fake_torch,
                'transformers': fake_transformers,
                'tokenizers': fake_tokenizers,
                'safetensors': fake_st,
                'safetensors.torch': fake_st_torch,
            }),
            mock.patch.object(emb.mtm, 'tokenize_section', side_effect=_fake_tokenize_section),
        ):
            v1, t1 = emb._embed_bge_m3_late(corpus, Path('/tmp/bge'), 'cpu')
            v2, t2 = emb._embed_minilm_indep(corpus, Path('/tmp/minilm'), 'cpu')
            v3, t3 = emb._embed_modernbert_large_late(corpus, Path('/tmp/mb'), 'cpu')
            v4, t4 = emb._embed_mv84_oof_hidden(corpus, Path('/tmp/mv84'), Path('/tmp/mb'), 'cpu')

        self.assertEqual(len(recorded_calls), 4)
        for env_snap, kwargs in recorded_calls:
            self.assertEqual(env_snap['HF_HUB_OFFLINE'], '1')
            self.assertEqual(env_snap['TRANSFORMERS_OFFLINE'], '1')
            self.assertEqual(env_snap['USE_HUB_KERNELS'], 'NO')
            self.assertIs(kwargs.get('local_files_only'), True)
            self.assertIs(kwargs.get('use_kernels'), False)
            self.assertIs(kwargs.get('output_loading_info'), True)

        for vecs, tim in ((v1, t1), (v2, t2), (v3, t3), (v4, t4)):
            self.assertEqual(vecs.shape, (2, 4))
            self.assertTrue(np.all(np.isfinite(vecs)))
            self.assertIn('model_load_seconds', tim)
            self.assertIn('cold_s_per_1k_words_basis', tim)
        self.assertIn('tokenize_seconds', t4)
        self.assertIn('cold_seconds_3seed_oof_wall', t4)
        self.assertIn('cold_3seed_oof_wall_s_per_1k_words', t4)


if __name__ == '__main__':
    unittest.main()
