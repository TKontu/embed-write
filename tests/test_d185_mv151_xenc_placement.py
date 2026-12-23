"""Unit tests for MV-151 (D-185) blind Step 1 freeze, self-supervised pair generation,
OOF threshold calibration, scoring, paired bootstrap deltas, and verdicts.

Uses synthetic fixtures ONLY — zero real corpus/private reads, zero ModernBERT-large weight
loading, blocked LLAMASWAP_URL, runs on pure CPU in < 2 s.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d185_mv151_xenc_placement as mv151


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def _build_synthetic_workspace(root: Path, *, overlap_test_half: bool = False, overlap_mv33: bool = False) -> mv151.At:
    """Create a complete synthetic Step 1 workspace with 5 Discovery docs (5 folds), 4 Public docs,
    fake model-dir files (tiny text placeholders, zero real weights), and pinned upstream stubs.
    """
    model_dir = root / 'model_dir'
    model_dir.mkdir(parents=True, exist_ok=True)
    for fname in mv151.MODERNBERT_LARGE_FILES:
        (model_dir / fname).write_text(f'synthetic-{fname}\n', encoding='utf-8')

    # 5 Discovery docs across 5 folds (1 doc per fold, 2 multi-paragraph sections each)
    disc_sec_rows: list[dict] = []
    disc_tbl_rows: list[dict] = []
    for f in range(5):
        doc_id = f'disc_doc_{f}'
        for s_idx in range(2):
            sec_id = f'sec_{s_idx}'
            p0 = [f'Disc {doc_id} {sec_id} P0 S0.', f'Disc {doc_id} {sec_id} P0 S1.']
            p1 = [f'Disc {doc_id} {sec_id} P1 S0.', f'Disc {doc_id} {sec_id} P1 S1.']
            disc_sec_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'paragraphs': [{'frame': p0}, {'frame': p1}],
            })
            for sent_i in range(4):
                disc_tbl_rows.append({
                    'doc': doc_id,
                    'section': sec_id,
                    'sentence': sent_i,
                    'fold': f,
                    'role': {'A': 'claim', 'B': 'claim'},
                })

    mv84_sections = root / 'mv84' / 'sections_compat.jsonl'
    table_discovery = root / 'mv134' / 'table-discovery.jsonl'
    _write_jsonl(mv84_sections, disc_sec_rows)
    _write_jsonl(table_discovery, disc_tbl_rows)

    # 4 Public OOD-01 docs, 1 multi-paragraph section each (4 perturbed + 4 clean)
    pub_sec_rows: list[dict] = []
    pub_tbl_rows: list[dict] = []
    mv146_main: list[dict] = []
    mv149_main: list[dict] = []
    mv149_qwen_reads: list[dict] = []

    for d_i in range(4):
        doc_id = f'pub_doc_{d_i}'
        sec_id = 'sec_0'
        p0 = [f'Pub {doc_id} P0 S0.', f'Pub {doc_id} P0 S1.', f'Pub {doc_id} P0 S2.']
        p1 = [f'Pub {doc_id} P1 S0.', f'Pub {doc_id} P1 S1.', f'Pub {doc_id} P1 S2.']
        pub_sec_rows.append({
            'doc': doc_id,
            'section': sec_id,
            'heading': f'Heading {d_i}',
            'source': 'arxiv',
            'paragraphs': [{'frame': p0}, {'frame': p1}],
        })
        for sent_i in range(6):
            pub_tbl_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'sentence': sent_i,
                'source': 'arxiv',
                'role': {'A': 'claim', 'B': 'claim'},
            })
        # Perturbed relocation: move P0[1] (orig_sent_idx=1) into P1 at insert_slot=1
        # Display order after relocation: P0 has 2 sents (S1, S2), P1 has 4 sents (S3, S4[planted], S5, S6)
        mv146_main.append({
            'kind': 'perturbed',
            'doc': doc_id,
            'section': sec_id,
            'orig_p_src': 0,
            'src_local_idx': 1,
            'orig_p_dest': 1,
            'insert_slot': 1,
            'orig_sent_idx': 1,
            'slot_bucket': 'middle',
            'planted_display_sid': 'S4',
            'planted_current_pid': 'P2',
            'true_home_pid': 'P1',
        })
        mv146_main.append({
            'kind': 'clean',
            'doc': doc_id,
            'section': sec_id,
        })
        # MV-149 top-4 candidates for perturbed & clean sections
        for rank, sid in enumerate(('S4', 'S1', 'S3', 'S6'), 1):
            iid = f'main-p-{d_i:03d}-r{rank}'
            mv149_main.append({
                'item_id': iid,
                'section_item_id': f'sec-p-{d_i:03d}',
                'doc_id': doc_id,
                'section': sec_id,
                'source': 'arxiv',
                'is_perturbed': True,
                'fast_rank': rank,
                'candidate_display_sid': sid,
                'candidate_current_pid': 'P2' if sid in ('S3', 'S4', 'S5', 'S6') else 'P1',
                'planted_display_sid': 'S4',
                'true_home_pid': 'P1',
                'slot_bucket': 'middle',
            })
            # MV-149 qwen gets d_i == 0 right (score 8 on S4), misses others
            sc = 8 if (d_i == 0 and sid == 'S4') else 2
            mv149_qwen_reads.append({
                'type': 'record',
                'stage': 'main',
                'item_id': iid,
                'reader': 'qwen',
                'model': 'c0.qwen3.8-27b-hq',
                'seconds': 1.5,
                'parsed': {
                    'misplacement_score': sc,
                    'target_paragraph': 'P1' if sc >= 6 else None,
                    'reason': 'synthetic',
                },
            })
        for rank, sid in enumerate(('S1', 'S2', 'S4', 'S5'), 1):
            iid = f'main-c-{d_i:03d}-r{rank}'
            mv149_main.append({
                'item_id': iid,
                'section_item_id': f'sec-c-{d_i:03d}',
                'doc_id': doc_id,
                'section': sec_id,
                'source': 'arxiv',
                'is_perturbed': False,
                'fast_rank': rank,
                'candidate_display_sid': sid,
                'candidate_current_pid': 'P1' if sid in ('S1', 'S2', 'S3') else 'P2',
                'planted_display_sid': None,
                'true_home_pid': None,
                'slot_bucket': None,
            })
            mv149_qwen_reads.append({
                'type': 'record',
                'stage': 'main',
                'item_id': iid,
                'reader': 'qwen',
                'model': 'c0.qwen3.8-27b-hq',
                'seconds': 1.5,
                'parsed': {
                    'misplacement_score': 1,
                    'target_paragraph': None,
                    'reason': 'synthetic',
                },
            })

    ood_sections = root / 'ood' / 'sections.jsonl'
    table_public = root / 'mv134' / 'table-public.jsonl'
    _write_jsonl(ood_sections, pub_sec_rows)
    _write_jsonl(table_public, pub_tbl_rows)

    mv146_freeze = root / 'mv146' / 'freeze.json'
    _write_json(mv146_freeze, {'row': 'MV-146', 'main_items': mv146_main})

    mv148_freeze = root / 'mv148' / 'freeze.json'
    _write_json(mv148_freeze, {'row': 'MV-148', 'gate': 'd182_mv148_local_coherence_proposer'})

    mv148_results = root / 'mv148' / 'results.json'
    _write_json(mv148_results, {
        'row': 'MV-148',
        'gate': 'd182_mv148_local_coherence_proposer',
        'splits': {'public_ood': {'arms': {'fast_local_coherence_logistic': {'pr_auc': {'figure': 0.5}}}}},
    })

    mv149_freeze = root / 'mv149' / 'freeze.json'
    _write_json(mv149_freeze, {'row': 'MV-149', 'gate': 'd183_mv149_graded_two_layer_verify', 'main_items': mv149_main})

    mv149_results = root / 'mv149' / 'results.json'
    _write_json(mv149_results, {
        'row': 'MV-149',
        'gate': 'd183_mv149_graded_two_layer_verify',
        'arms': {
            'qwen_top4_argmax_fixed_ge6': {
                'counts': {'tp': 1, 'n_perturbed': 4},
                'r_exact': {'figure': 0.25},
            },
        },
    })
    mv149_qwen_reads_path = root / 'mv149' / 'qwen_reads.jsonl'
    _write_jsonl(mv149_qwen_reads_path, mv149_qwen_reads)

    test_half_docs = ['test_doc_0', 'test_doc_1']
    if overlap_test_half:
        test_half_docs.append('pub_doc_0')
    mv40_freeze = root / 'mv40' / 'freeze.json'
    _write_json(mv40_freeze, {
        'test': {'order': [{'section': [d, 's0']} for d in test_half_docs]},
        'discovery': {'order': [{'section': [f'disc_doc_{f}', 's0']} for f in range(5)]},
    })

    mv33_docs = ['mv33_doc_0']
    if overlap_mv33:
        mv33_docs.append('disc_doc_0')
    mv33_freeze = root / 'mv33' / 'freeze.json'
    _write_json(mv33_freeze, {'sections': [{'key': [d, 's0']} for d in mv33_docs]})

    return mv151.At(
        out=root / 'out_mv151',
        model_dir=model_dir,
        mv84_sections=mv84_sections,
        table_discovery=table_discovery,
        ood_sections=ood_sections,
        table_public=table_public,
        mv146_freeze=mv146_freeze,
        mv148_freeze=mv148_freeze,
        mv148_results=mv148_results,
        mv149_freeze=mv149_freeze,
        mv149_results=mv149_results,
        mv149_qwen_reads=mv149_qwen_reads_path,
        mv40_freeze=mv40_freeze,
        mv33_freeze=mv33_freeze,
        expected_sha256=None,
    )


class TestMV151XencPlacement(unittest.TestCase):
    def setUp(self) -> None:
        self._old_url = os.environ.get('LLAMASWAP_URL')
        os.environ['LLAMASWAP_URL'] = 'http://127.0.0.1:9'

    def tearDown(self) -> None:
        if self._old_url is None:
            os.environ.pop('LLAMASWAP_URL', None)
        else:
            os.environ['LLAMASWAP_URL'] = self._old_url

    def test_format_candidate_input_slot_replacement(self) -> None:
        para = ['First sentence.', 'Target sentence.', 'Third sentence.']
        text = mv151.format_candidate_input('Target sentence.', para, 1)
        self.assertEqual(
            text,
            '[TARGET] Target sentence. [/TARGET] [PARAGRAPH] First sentence. [SLOT] Third sentence. [/PARAGRAPH]',
        )
        # Start and end slots
        text_start = mv151.format_candidate_input('First sentence.', para, 0)
        self.assertTrue(text_start.endswith('[PARAGRAPH] [SLOT] Target sentence. Third sentence. [/PARAGRAPH]'))
        text_end = mv151.format_candidate_input('Third sentence.', para, 2)
        self.assertTrue(text_end.endswith('[PARAGRAPH] First sentence. Target sentence. [SLOT] [/PARAGRAPH]'))

        # Out-of-bounds position must refuse
        with self.assertRaises(SystemExit):
            mv151.format_candidate_input('X', para, 3)

    def test_self_supervised_pair_generation_deterministic_and_isolated(self) -> None:
        sections = [
            {
                'doc': 'doc_a',
                'section': 's1',
                'fold': 0,
                'paragraphs': [['A0.', 'A1.'], ['B0.', 'B1.'], ['C0.']],
            },
            {
                'doc': 'doc_b',
                'section': 's1',
                'fold': 1,
                'paragraphs': [['D0.', 'D1.'], ['E0.', 'E1.']],
            },
        ]
        pairs_f0_a = mv151.generate_fold_training_pairs(sections, val_fold=0, seed=151010)
        pairs_f0_b = mv151.generate_fold_training_pairs(sections, val_fold=0, seed=151010)
        self.assertEqual(pairs_f0_a, pairs_f0_b)

        # Strictly fold doc isolation: only fold != 0 ('doc_b') enters training
        self.assertTrue(all(p['doc'] == 'doc_b' for p in pairs_f0_a))
        self.assertTrue(all(p['fold'] != 0 for p in pairs_f0_a))

        pos = [p for p in pairs_f0_a if p['label'] == 1]
        neg = [p for p in pairs_f0_a if p['label'] == 0]
        self.assertEqual(len(pos), 4)
        self.assertEqual(len(neg), 4)

        # Zero same-paragraph positives
        for p in pos:
            self.assertNotEqual(p['src_para_idx'], p['host_para_idx'])
            self.assertIn('[TARGET]', p['text'])
            self.assertIn('[SLOT]', p['text'])
        for n in neg:
            self.assertEqual(n['src_para_idx'], n['host_para_idx'])
            self.assertIn('[SLOT]', n['text'])

    def test_oof_tau_calibration_and_fallback(self) -> None:
        # 4 perturbed + 4 clean sections across 4 docs
        sections = []
        probs_good = {}
        for i in range(4):
            sid_p = f'sec-p-{i}'
            sid_c = f'sec-c-{i}'
            sections.append({
                'section_item_id': sid_p,
                'doc_id': f'd{i}',
                'is_perturbed': True,
                'planted_display_sid': 'S2',
                'slot_bucket': 'middle',
                'sentence_ids': ['S1', 'S2', 'S3'],
                'top4_sids': ['S1', 'S2', 'S3'],
            })
            sections.append({
                'section_item_id': sid_c,
                'doc_id': f'd{i}',
                'is_perturbed': False,
                'planted_display_sid': None,
                'slot_bucket': None,
                'sentence_ids': ['S1', 'S2', 'S3'],
                'top4_sids': ['S1', 'S2', 'S3'],
            })
            # Perturbed planted S2 gets 0.90; clean max gets 0.30
            probs_good[sid_p] = {'S1': 0.20, 'S2': 0.90, 'S3': 0.10}
            probs_good[sid_c] = {'S1': 0.30, 'S2': 0.20, 'S3': 0.10}

        cal = mv151.calibrate_tau_oof(sections, probs_good, n_docs=4, restrict_to_top4=False)
        self.assertFalse(cal['used_fallback'])
        self.assertGreaterEqual(cal['oof_r_exact'], 0.99)
        self.assertGreaterEqual(cal['oof_p_op'], 0.99)
        self.assertLessEqual(cal['oof_ff_clean_per_doc'], 0.0)
        self.assertGreater(cal['tau_oof'], 0.30)
        self.assertLessEqual(cal['tau_oof'], 0.90)

        # Fallback case: no threshold clears P_op >= 0.70 (clean scores higher than perturbed)
        probs_bad = {}
        for i in range(4):
            probs_bad[f'sec-p-{i}'] = {'S1': 0.50, 'S2': 0.40, 'S3': 0.10}
            probs_bad[f'sec-c-{i}'] = {'S1': 0.80, 'S2': 0.20, 'S3': 0.10}
        cal_fb = mv151.calibrate_tau_oof(sections, probs_bad, n_docs=4, restrict_to_top4=False)
        self.assertTrue(cal_fb['used_fallback'])
        self.assertLessEqual(cal_fb['oof_ff_clean_per_doc'], 1.0)

    def test_verdict_boundaries_in_strict_order(self) -> None:
        # 1. Clears G-05 bar (P_op >= 0.70, R_exact >= 0.50, FF_clean/doc <= 1.0)
        v1 = mv151.evaluate_verdicts({
            'xenc_all_argmax_tau_oof': {
                'p_op': 0.70, 'r_exact': 0.50, 'ff_clean_per_doc': 1.0, 'delta_r_exact_ci_lo': -0.05,
            },
            'xenc_top4_argmax_tau_oof': {
                'p_op': 0.50, 'r_exact': 0.20, 'ff_clean_per_doc': 2.0, 'delta_r_exact_ci_lo': -0.10,
            },
        })
        self.assertEqual(v1['xenc_operational_verdict'], 'xenc_clears_g05_bar')

        # 2. Improves over MV-149 (not clears, P_op >= 0.70, FF <= 1.0, R_exact >= 0.35, delta CI lo > 0)
        v2 = mv151.evaluate_verdicts({
            'xenc_all_argmax_tau_oof': {
                'p_op': 0.75, 'r_exact': 0.4999, 'ff_clean_per_doc': 0.50, 'delta_r_exact_ci_lo': 0.0001,
            },
            'xenc_top4_argmax_tau_oof': {
                'p_op': 0.60, 'r_exact': 0.30, 'ff_clean_per_doc': 0.50, 'delta_r_exact_ci_lo': -0.02,
            },
        })
        self.assertEqual(v2['xenc_operational_verdict'], 'xenc_improves_over_mv149')

        # 3. Insufficient when delta CI lo == 0.0 (strict > 0.0 required)
        v3 = mv151.evaluate_verdicts({
            'xenc_all_argmax_tau_oof': {
                'p_op': 0.75, 'r_exact': 0.45, 'ff_clean_per_doc': 0.50, 'delta_r_exact_ci_lo': 0.0,
            },
            'xenc_top4_argmax_tau_oof': {
                'p_op': 0.69, 'r_exact': 0.60, 'ff_clean_per_doc': 0.50, 'delta_r_exact_ci_lo': 0.20,
            },
        })
        self.assertEqual(v3['xenc_operational_verdict'], 'xenc_insufficient_for_g05')

        # 4. NaN/None fails closed to insufficient
        v4 = mv151.evaluate_verdicts({
            'xenc_all_argmax_tau_oof': {
                'p_op': float('nan'), 'r_exact': 0.90, 'ff_clean_per_doc': 0.0, 'delta_r_exact_ci_lo': 0.5,
            },
            'xenc_top4_argmax_tau_oof': {
                'p_op': None, 'r_exact': 0.90, 'ff_clean_per_doc': 0.0, 'delta_r_exact_ci_lo': 0.5,
            },
        })
        self.assertEqual(v4['xenc_operational_verdict'], 'xenc_insufficient_for_g05')

    def test_scoring_and_paired_deltas_with_synthetic_predictions(self) -> None:
        all_docs = [f'pub_doc_{i}' for i in range(4)]
        sections = []
        ens_probs = {}
        mv148_scores = {}
        for i, d in enumerate(all_docs):
            sp = f'sec-p-{i:03d}'
            sc = f'sec-c-{i:03d}'
            sections.append({
                'section_item_id': sp,
                'doc_id': d,
                'is_perturbed': True,
                'planted_display_sid': 'S4',
                'slot_bucket': 'middle',
                'sentence_ids': ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'],
                'top4_sids': ['S4', 'S1', 'S3', 'S6'],
            })
            sections.append({
                'section_item_id': sc,
                'doc_id': d,
                'is_perturbed': False,
                'planted_display_sid': None,
                'slot_bucket': None,
                'sentence_ids': ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'],
                'top4_sids': ['S1', 'S2', 'S4', 'S5'],
            })
            # Cross-encoder gets all 4 perturbed right (0.95 on S4) and 0 clean FPs (max 0.2)
            ens_probs[sp] = {'S1': 0.1, 'S2': 0.1, 'S3': 0.1, 'S4': 0.95, 'S5': 0.1, 'S6': 0.1}
            ens_probs[sc] = {'S1': 0.2, 'S2': 0.1, 'S3': 0.1, 'S4': 0.1, 'S5': 0.1, 'S6': 0.1}
            # MV-148 baseline gets weaker scores
            mv148_scores[sp] = {'S1': 0.6, 'S2': 0.5, 'S3': 0.4, 'S4': 0.55, 'S5': 0.2, 'S6': 0.1}
            mv148_scores[sc] = {'S1': 0.5, 'S2': 0.4, 'S3': 0.3, 'S4': 0.2, 'S5': 0.1, 'S6': 0.1}

        mv149_tp_doc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        res_all = mv151.evaluate_ood_arm(
            sections,
            ens_probs,
            tau_oof=0.5,
            all_docs=all_docs,
            restrict_to_top4=False,
            bootstrap_draws=200,
            bootstrap_seed=mv151.BOOT_SEED_ALL,
            mv149_tp_doc=mv149_tp_doc,
            mv148_scores=mv148_scores,
        )
        self.assertEqual(res_all['counts']['tp'], 4)
        self.assertEqual(res_all['counts']['fp_clean'], 0)
        self.assertEqual(res_all['counts']['fp_wrong_sent_in_perturbed'], 0)
        self.assertAlmostEqual(res_all['r_exact']['figure'], 1.0)
        self.assertAlmostEqual(res_all['p_op']['figure'], 1.0)
        self.assertAlmostEqual(res_all['ff_clean_per_doc']['figure'], 0.0)
        self.assertAlmostEqual(res_all['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['figure'], 0.75)
        self.assertGreater(res_all['delta_pr_auc_vs_mv148_local_coherence_full']['figure'], 0.0)

        res_top4 = mv151.evaluate_ood_arm(
            sections,
            ens_probs,
            tau_oof=0.5,
            all_docs=all_docs,
            restrict_to_top4=True,
            bootstrap_draws=200,
            bootstrap_seed=mv151.BOOT_SEED_TOP4,
            mv149_tp_doc=mv149_tp_doc,
            mv148_scores=mv148_scores,
        )
        self.assertEqual(res_top4['counts']['tp'], 4)

    def test_freeze_verify_freeze_mutation_and_extra_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            at = _build_synthetic_workspace(root)
            frz = mv151.freeze(at)
            self.assertTrue(frz['ok'])
            self.assertEqual(frz['files'], ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['isolation']['public_vs_test_half_overlap'], 0)
            self.assertEqual(frz['isolation']['discovery_vs_test_half_overlap'], 0)
            self.assertEqual(frz['isolation']['discovery_vs_public_overlap'], 0)
            self.assertEqual(frz['isolation']['public_vs_mv33_overlap'], 0)
            self.assertEqual(frz['isolation']['discovery_vs_mv33_overlap'], 0)

            vf = mv151.verify_freeze(at)
            self.assertTrue(vf['ok'])
            self.assertEqual(vf['files'], ['freeze.json'])

            # Extra unexpected file in out must fail closed
            extra = at.out / 'stray.txt'
            extra.write_text('stray', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv151.verify_freeze(at)
            extra.unlink()

            # Mutating a model-dir file must fail closed
            (at.model_dir / 'config.json').write_text('mutated\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv151.verify_freeze(at)

    def test_overlap_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            at_th = _build_synthetic_workspace(Path(td) / 'th', overlap_test_half=True)
            with self.assertRaises(SystemExit):
                mv151.freeze(at_th)

            at_m33 = _build_synthetic_workspace(Path(td) / 'm33', overlap_mv33=True)
            with self.assertRaises(SystemExit):
                mv151.freeze(at_m33)

    def test_end_to_end_synthetic_train_eval_score_and_step2_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            at = _build_synthetic_workspace(root)
            frz = mv151.freeze(at)
            self.assertTrue(frz['ok'])

            def _mock_scorer(texts: list[str]) -> np.ndarray:
                # Deterministic mock: sentence with 'P0 S1.' inside a P1 paragraph scores 0.90, else 0.15
                vals = []
                for t in texts:
                    if 'P0 S1.' in t.split('[/TARGET]')[0] and 'P1 ' in t.split('[PARAGRAPH]')[1]:
                        vals.append(0.90)
                    else:
                        vals.append(0.15)
                return np.asarray(vals, dtype=np.float64)

            def _mock_trainer(model_dir, train_pairs, *, fold, seed, save_path):
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(b'mock-ckpt')
                return _mock_scorer, {
                    'fold': fold,
                    'seed': seed,
                    'n_train_pairs': len(train_pairs),
                    'train_seconds': 0.01,
                }

            for f in range(mv151.N_FOLDS):
                tf = mv151.train_fold(at, fold=f, trainer_fn=_mock_trainer)
                self.assertTrue(tf['ok'])
                self.assertEqual(tf['fold'], f)

            eo = mv151.eval_ood(at, fold=0, scorer_fn=_mock_scorer)
            self.assertTrue(eo['ok'])

            mv148_override = {
                f'sec-p-{i:03d}': {'S1': 0.6, 'S2': 0.5, 'S3': 0.4, 'S4': 0.55, 'S5': 0.2, 'S6': 0.1}
                for i in range(4)
            }
            res = mv151.score(at, bootstrap_draws=100, mv148_scores_override=mv148_override)
            self.assertEqual(res['row'], 'MV-151')
            self.assertEqual(res['verdicts']['xenc_operational_verdict'], 'xenc_clears_g05_bar')
            self.assertIn('xenc_all_argmax_tau_oof', res['arms'])
            self.assertIn('xenc_top4_argmax_tau_oof', res['arms'])
            self.assertEqual(
                res['discovery_oof_calibration']['xenc_top4_argmax_tau_oof']['tau_oof_source'],
                'shared_from_xenc_all_discovery_oof',
            )
            self.assertEqual(
                res['arms']['xenc_top4_argmax_tau_oof']['tau_oof_source'],
                'shared_from_xenc_all_discovery_oof',
            )
            self.assertEqual(
                res['discovery_oof_calibration']['xenc_top4_argmax_tau_oof']['tau_oof'],
                res['discovery_oof_calibration']['xenc_all_argmax_tau_oof']['tau_oof'],
            )

            # Step 2 verify-freeze succeeds with allow_step2=True, refuses with allow_step2=False
            self.assertTrue(mv151.verify_freeze(at, allow_step2=True)['ok'])
            with self.assertRaises(SystemExit):
                mv151.verify_freeze(at, allow_step2=False)

            # In-flight mtm._atomic_json .part temp files inside fold-* are ignored under allow_step2=True
            for part_name in ('train_meta.json.part', 'oof_preds.json.part', 'ood_preds.json.part'):
                part_file = at.out / 'fold-0' / part_name
                part_file.write_text('{', encoding='utf-8')
                self.assertTrue(mv151.verify_freeze(at, allow_step2=True)['ok'])
                part_file.unlink()

            # Non-matching .part file inside fold-0 must still fail closed
            bad_part = at.out / 'fold-0' / 'stray.json.part'
            bad_part.write_text('{', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv151.verify_freeze(at, allow_step2=True)
            bad_part.unlink()

            # Top-level .part file must still fail closed
            top_part = at.out / 'results.json.part'
            top_part.write_text('{', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv151.verify_freeze(at, allow_step2=True)
            top_part.unlink()

            # Stray file inside fold-0 must fail closed even with allow_step2=True
            stray = at.out / 'fold-0' / 'extra.bin'
            stray.write_bytes(b'x')
            with self.assertRaises(SystemExit):
                mv151.verify_freeze(at, allow_step2=True)

    def test_section_argmax_restrict_to_top4_refuses_missing_or_empty_top4(self) -> None:
        sec_missing = {
            'section_item_id': 'disc-p-000',
            'sentence_ids': ['S1', 'S2', 'S3'],
        }
        sec_empty = {
            'section_item_id': 'disc-p-001',
            'sentence_ids': ['S1', 'S2', 'S3'],
            'top4_sids': [],
        }
        probs = {'S1': 0.2, 'S2': 0.9, 'S3': 0.1}
        with self.assertRaises(SystemExit):
            mv151._section_argmax_from_probs(sec_missing, probs, restrict_to_top4=True)
        with self.assertRaises(SystemExit):
            mv151._section_argmax_from_probs(sec_empty, probs, restrict_to_top4=True)

    def test_reconstruct_mv148_public_scores_accepts_list_sent_indices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            at = _build_synthetic_workspace(root)
            _write_json(at.mv148_results, {
                'row': 'MV-148',
                'gate': 'd182_mv148_local_coherence_proposer',
                'splits': {
                    'public_ood': {
                        'frozen_transfer_fits': {
                            'fast_local_coherence_logistic': {'w': [0.5, -0.25]},
                        },
                    },
                },
            })
            pub_eval_secs = [
                {
                    'section_item_id': 'sec-p-000',
                    'doc_id': 'pub_doc_0',
                    'section': 'sec_0',
                    'is_perturbed': True,
                },
            ]
            fake_pub_pert = [{'sec_key': ('pub_doc_0', 'sec_0'), 'pert_paras': [['A.', 'B.'], ['C.']]}]
            fake_sf = {
                'sent_indices': [0, 1, 2],  # Python list[int], matching mv148.extract_section_features
                'X': np.zeros((3, 2), dtype=np.float64),
            }
            fake_scores = np.asarray([0.12, 0.87, 0.34], dtype=np.float64)

            with (
                mock.patch.object(mv151.mv149, '_to_mv147_at_for_loading', return_value=object()),
                mock.patch.object(mv151.mv147, '_load_public_feature_records', return_value=[]),
                mock.patch.object(mv151.mv145, '_build_aligned_eligible', return_value=([], {})),
                mock.patch.object(
                    mv151.mv148, 'build_public_perturbed_sections_from_mv146', return_value=fake_pub_pert,
                ),
                mock.patch.object(mv151.mv148, 'extract_section_features', return_value=fake_sf),
                mock.patch.object(mv151.mv145, '_predict_fast_logistic', return_value=fake_scores),
            ):
                reconstructed = mv151._reconstruct_mv148_public_scores(at, pub_eval_secs)

            self.assertEqual(
                reconstructed,
                {'sec-p-000': {'S1': 0.12, 'S2': 0.87, 'S3': 0.34}},
            )


if __name__ == '__main__':
    unittest.main()
