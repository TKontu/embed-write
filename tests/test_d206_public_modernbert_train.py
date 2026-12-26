"""Offline unit tests for experiments/d206_public_modernbert_train.py (R313/A824).

Runs under /work/embed-write/.venv/bin/python with zero GPU or torch/transformers/safetensors
dependencies (verifies lazy imports per I9).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import stat
import tempfile
import unittest

from experiments import d206_public_modernbert_train as mod


class LazyImportTest(unittest.TestCase):
    def test_no_top_level_heavy_imports(self):
        src = Path(mod.__file__).read_text(encoding='utf-8')
        tree = ast.parse(src, filename=str(mod.__file__))
        forbidden = {'torch', 'transformers', 'safetensors', 'numpy'}
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split('.')[0])
        self.assertEqual(top_imports & forbidden, set(),
                         f'Heavy packages must be imported lazily inside functions: {top_imports & forbidden}')


class CanonicalTaxonomyAndGuardsTest(unittest.TestCase):
    def test_canonical_roles_and_marks(self):
        self.assertEqual(len(mod.ROLE_CLASSES), 9)
        self.assertEqual(mod.ROLE_CLASSES[8], 'other')
        self.assertEqual(mod.ROLE_CLASSES[:8], mod.ROLES)
        self.assertEqual(len(mod.MARKS), 8)
        self.assertEqual(mod.MARKS[-1], 'states_own_conclusion')

    def test_isolation_guard_passes_on_clean_manifests(self):
        train_manifest = {
            'documents': [
                {'doc_id': f'arxiv_clean_{i}', 'license': 'CC BY 4.0', 'domain': 'arxiv_cs'}
                for i in range(4)
            ]
        }
        ood_manifest = {
            'documents': [
                {'doc_id': f'gutenberg_clean_{i}', 'license': 'Public Domain (Project Gutenberg)', 'domain': 'gutenberg_essays_humanities'}
                for i in range(2)
            ]
        }
        report = mod.verify_public_isolation(
            train_manifest,
            ood_manifest,
            train_section_docs={f'arxiv_clean_{i}' for i in range(4)},
            train_table_docs={f'arxiv_clean_{i}' for i in range(4)},
            ood_table_docs={f'gutenberg_clean_{i}' for i in range(2)},
        )
        self.assertEqual(report['doc_overlap'], 0)
        self.assertEqual(report['disallowed_marker_hits'], 0)
        mod.assert_sanitized_summary(report)
        self.assertEqual(report['n_train_docs'], 4)
        self.assertEqual(report['n_ood_docs'], 2)

    def test_isolation_guard_rejects_overlap_bad_license_and_private_marker(self):
        clean_train = {'documents': [{'doc_id': 'doc_a', 'license': 'CC BY 4.0'}]}
        overlap_ood = {'documents': [{'doc_id': 'doc_a', 'license': 'CC BY 4.0'}]}
        with self.assertRaises(ValueError):
            mod.verify_public_isolation(clean_train, overlap_ood, {'doc_a'}, {'doc_a'}, {'doc_a'})

        bad_lic = {'documents': [{'doc_id': 'doc_b', 'license': 'All Rights Reserved'}]}
        with self.assertRaises(ValueError):
            mod.verify_public_isolation(clean_train, bad_lic, {'doc_a'}, {'doc_a'}, {'doc_b'})

        priv_doc = {'documents': [{'doc_id': 'mv33_secret_doc', 'license': 'CC BY 4.0'}]}
        with self.assertRaises(ValueError):
            mod.verify_public_isolation(clean_train, priv_doc, {'doc_a'}, {'doc_a'}, {'mv33_secret_doc'})


class PartialStretchJoinAndStratifiedFoldsTest(unittest.TestCase):
    def test_partial_stretch_join_keeps_trailing_context_with_zero_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            sec_path = Path(tmp) / 'sections.jsonl'
            tbl_path = Path(tmp) / 'table.jsonl'
            sec_row = {
                'doc': 'doc_0',
                'section': 's0',
                'heading': 'Introduction',
                'domain': 'arxiv_cs',
                'source': 'arxiv',
                'license': 'CC BY 4.0',
                'split': 'train',
                'paragraphs': [
                    {'paragraph': 0, 'frame': ['S0 text.', 'S1 text.']},
                    {'paragraph': 1, 'frame': ['S2 trailing unlabelled.']},
                ],
            }
            sec_path.write_text(json.dumps(sec_row) + '\n', encoding='utf-8')
            tbl_rows = [
                {
                    'doc': 'doc_0', 'section': 's0', 'sentence': 0,
                    'role': {'A': 'define_or_classify', 'B': 'define_or_classify'},
                    'marks': {m: {'A': 'no', 'B': 'no'} for m in mod.MARKS},
                },
                {
                    'doc': 'doc_0', 'section': 's0', 'sentence': 1,
                    'role': {'A': 'define_or_classify', 'B': 'compare_or_contrast'},
                    'marks': {m: {'A': 'yes', 'B': 'no'} for m in mod.MARKS},
                },
            ]
            tbl_path.write_text('\n'.join(json.dumps(r) for r in tbl_rows) + '\n', encoding='utf-8')
            sections = mod.load_section_dataset(sec_path, tbl_path)
            self.assertEqual(len(sections), 1)
            sec = sections[0]
            self.assertEqual(len(sec['sentences']), 3)
            self.assertEqual(sec['para_ids'], [0, 0, 1])
            self.assertIsNotNone(sec['targets'][0])
            self.assertIsNotNone(sec['targets'][1])
            self.assertIsNone(sec['targets'][2])

            q0, w0 = mod.encode_role_target(sec['targets'][0], w_split_role=0.35)
            q1, w1 = mod.encode_role_target(sec['targets'][1], w_split_role=0.35)
            q2, w2 = mod.encode_role_target(sec['targets'][2], w_split_role=0.35)
            self.assertAlmostEqual(w0, 1.0)
            self.assertAlmostEqual(sum(q0), 1.0, places=6)
            self.assertAlmostEqual(w1, 0.35)
            self.assertAlmostEqual(sum(q1), 1.0, places=6)
            self.assertAlmostEqual(w2, 0.0)
            self.assertEqual(sum(q2), 0.0)

    def test_stratified_5fold_split_places_cal_val_in_fold_0_with_zero_overlap(self):
        strata = [f'stratum_{s}' for s in range(8)]
        doc_meta = {}
        for s_idx, st in enumerate(strata):
            for i in range(10):
                doc_id = f'doc_{s_idx}_{i:02d}'
                doc_meta[doc_id] = {
                    'domain': st,
                    'split': 'cal_val' if i == 0 else 'train',
                }
        folds = mod.build_stratified_doc_folds(doc_meta, n_folds=5, seed=202601)
        self.assertEqual(len(folds), 5)
        seen = set()
        for f_idx, fold_docs in enumerate(folds):
            self.assertEqual(len(fold_docs), 16)
            self.assertEqual(len(seen & set(fold_docs)), 0)
            seen.update(fold_docs)
            by_st = {}
            for d in fold_docs:
                st = doc_meta[d]['domain']
                by_st[st] = by_st.get(st, 0) + 1
            self.assertEqual(len(by_st), 8)
            for cnt in by_st.values():
                self.assertEqual(cnt, 2)
        self.assertEqual(len(seen), 80)
        cal_val_docs = {d for d, m in doc_meta.items() if m['split'] == 'cal_val'}
        self.assertTrue(cal_val_docs.issubset(set(folds[0])))


class DistillationLossAndWeightsTest(unittest.TestCase):
    def test_role_and_mark_encoding_and_weights(self):
        # Agreed role with label smoothing eps=0.03
        target_agreed = {
            'role': {'A': 'propose_or_recommend', 'B': 'propose_or_recommend'},
            'marks': {
                'hedged': {'A': 'yes', 'B': 'yes'},
                'cites_source': {'A': 'no', 'B': 'no'},
                'quantified': {'A': 'yes', 'B': 'no'},
                'evaluative': {'A': None, 'B': 'no'},
                'comparative_or_contrastive': {'A': 'no', 'B': 'unsure'},
                'causal_or_explanatory': {'A': 'no', 'B': 'no'},
                'signposting_or_metadiscourse': {'A': 'no', 'B': 'no'},
                'states_own_conclusion': {'A': 'no', 'B': 'no'},
            },
        }
        q, w = mod.encode_role_target(target_agreed, w_split_role=0.35, label_smoothing=0.03)
        self.assertAlmostEqual(w, 1.0)
        self.assertAlmostEqual(q[0], 0.97 + 0.03 / 9.0, places=6)
        self.assertAlmostEqual(q[1], 0.03 / 9.0, places=6)

        # Split role with agreed-only arm -> w=0.0
        target_split = {'role': {'A': 'define_or_classify', 'B': 'other'}, 'marks': {}}
        _, w_a2 = mod.encode_role_target(target_split, w_split_role=0.0)
        q_a3, w_a3 = mod.encode_role_target(target_split, w_split_role=0.35)
        self.assertAlmostEqual(w_a2, 0.0)
        self.assertAlmostEqual(w_a3, 0.35)
        self.assertAlmostEqual(q_a3[mod.ROLE_CLASSES.index('define_or_classify')], 0.5)
        self.assertAlmostEqual(q_a3[8], 0.5)

        # Marks encoding
        ys, ws = mod.encode_mark_targets(target_agreed, w_split_mark=0.20)
        self.assertAlmostEqual(ys[0], 0.98)
        self.assertAlmostEqual(ws[0], 1.0)
        self.assertAlmostEqual(ys[1], 0.01)
        self.assertAlmostEqual(ws[1], 1.0)
        self.assertAlmostEqual(ys[2], 0.50)
        self.assertAlmostEqual(ws[2], 0.20)
        self.assertAlmostEqual(ws[3], 0.0)
        self.assertAlmostEqual(ws[4], 0.0)

        # Power-tempered class weights mean == 1.0 and rarer class gets larger weight
        eff_mass = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0]
        alphas = mod.compute_role_class_weights(eff_mass, gamma=0.25)
        self.assertAlmostEqual(sum(alphas) / len(alphas), 1.0, places=6)
        self.assertGreater(alphas[0], alphas[-1])

        # Damped positive weight clipping [1.0, 2.5]
        self.assertAlmostEqual(mod.compute_mark_pos_weight(n_yes=100, n_no=100), 1.0)
        self.assertAlmostEqual(mod.compute_mark_pos_weight(n_yes=100, n_no=50), 1.0)
        self.assertAlmostEqual(mod.compute_mark_pos_weight(n_yes=1, n_no=10000), 2.5)
        mid = mod.compute_mark_pos_weight(n_yes=100, n_no=900)
        self.assertAlmostEqual(mid, 9.0 ** 0.35, places=6)


class CalibrationAndSanitizationTest(unittest.TestCase):
    def test_temperature_scaling_reduces_overconfident_nll(self):
        # Construct overconfident logits: mostly right with huge magnitude, 10% wrong
        logits = []
        labels = []
        for i in range(100):
            c = i % 9
            row = [-6.0] * 9
            if i < 90:
                row[c] = 6.0
            else:
                row[(c + 1) % 9] = 6.0
            logits.append(row)
            labels.append(c)
        nll_before = mod.multiclass_nll(logits, labels, temperature=1.0)
        t_opt = mod.fit_multiclass_temperature(logits, labels)
        nll_after = mod.multiclass_nll(logits, labels, temperature=t_opt)
        self.assertGreater(t_opt, 1.0)
        self.assertLess(nll_after, nll_before)

    def test_wilson_ucb90_and_tau_5pct_solver(self):
        # 500 observations (2 seeds -> n_eff=250):
        # 420 high-conf [0.90..0.99] all correct (err=0.0, n_eff=210 >= 200 -> UCB90 < 0.05)
        # 80 low-conf [0.40..0.60] all wrong
        confs = [0.95] * 420 + [0.50] * 80
        correct = [1] * 420 + [0] * 80
        res = mod.solve_wilson_tau(confs, correct, alpha=0.05, n_seeds=2, min_n_eff=200)
        self.assertTrue(res['feasible'])
        self.assertLessEqual(res['ucb90'], 0.05)
        self.assertGreaterEqual(res['n_eff'], 200.0)
        self.assertGreater(res['tau'], 0.50)
        self.assertLessEqual(res['tau'], 0.95)

    def test_sanitized_eval_summary_rejects_prose_and_private_tokens(self):
        good = {
            'schema_version': 'd206-eval-summary-v1',
            'basis': 'LLM-built / public-only provisional',
            'expert_count': 0,
            'overall': {'role_kappa': 0.81},
        }
        mod.assert_sanitized_summary(good)

        bad_priv = {'note': 'compared against mv33 baseline'}
        with self.assertRaises(ValueError):
            mod.assert_sanitized_summary(bad_priv)

        bad_prose = {'text': 'This is raw corpus prose that must never appear.'}
        with self.assertRaises(ValueError):
            mod.assert_sanitized_summary(bad_prose)

        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / 'eval_summary.json'
            mod.write_sanitized_json(out_p, good)
            mode = stat.S_IMODE(out_p.stat().st_mode)
            self.assertEqual(mode, 0o600)


if __name__ == '__main__':
    unittest.main()
