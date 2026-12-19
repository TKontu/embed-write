"""Tests for MV-119 Step 1: D-112 G-07.2 Context-Enriched Top-40 Listwise Local-LLM Support Retrieval Rescue."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g07_ctx40_support_rescue as mv119
from experiments import d112_g07_evprior_rerank_rescue as mv110
from experiments import d112_g07_modernbert_xenc_rescue as mv112
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_g07_evprior_rerank_rescue import _build_synthetic_mv110_fixture
from tests.test_d112_g07_support_retrieval_and_cross_para import _write_jsonl


def _build_synthetic_mv119_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 8,
    sections_per_doc: int = 2,
    paras_per_sec: int = 4,
    dim: int = 16,
    seed: int = 119901,
) -> dict:
    """Build synthetic upstream fixture (11 pinned files: mv84+mv104+mv110+mv112+v3_units) for MV-119 tests."""
    mv119_out = root / 'mv119-r313'
    record_path = root / 'mv119_prereg.json'

    if opaque_bytes_for_blindness:
        mv84_dir = root / 'mv84'
        mv104_dir = root / 'mv104'
        mv110_dir = root / 'mv110'
        mv112_dir = root / 'mv112'
        v3_dir = root / 'v3_units'
        for d in (mv84_dir, mv104_dir, mv110_dir, mv112_dir, v3_dir):
            d.mkdir(parents=True, exist_ok=True)

        expected_sha256: dict[str, dict[str, str]] = {}
        for group, base_dir, files in (
            ('mv84', mv84_dir, mv119.MV84_PINNED_FILES),
            ('mv104', mv104_dir, mv119.MV104_PINNED_FILES),
            ('mv110', mv110_dir, mv119.MV110_PINNED_FILES),
            ('mv112', mv112_dir, mv119.MV112_PINNED_FILES),
        ):
            expected_sha256[group] = {}
            for name in files:
                p = base_dir / name
                p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_' + group.encode() + b'_' + name.encode())
                expected_sha256[group][name] = _sha256_file(p)

        # Test symlink resolution via os.path.realpath on v3_units
        real_units = v3_dir / 'real_units_target.bin'
        real_units.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_v3_units_target')
        units_path = v3_dir / 'units-sentence.jsonl'
        units_path.symlink_to(real_units)
        expected_sha256['v3_units'] = {units_path.name: _sha256_file(real_units)}

        return {
            'mv84_dir': mv84_dir,
            'mv104_dir': mv104_dir,
            'mv110_dir': mv110_dir,
            'mv112_dir': mv112_dir,
            'units_path': units_path,
            'mv119_out': mv119_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build full synthetic MV-110 upstream first
    fx110 = _build_synthetic_mv110_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        dim=dim,
        seed=seed,
    )
    mv110.freeze(
        mv84_dir=fx110['mv84_dir'],
        mv90_results_path=fx110['mv90_results_path'],
        mv92_dir=fx110['mv92_dir'],
        mv94_dir=fx110['mv94_dir'],
        mv104_dir=fx110['mv104_dir'],
        out=fx110['mv110_out'],
        record_path=fx110['record_path'],
        expected_sha256=fx110['expected_sha256'],
    )
    man110 = mv110.build_candidates(
        out=fx110['mv110_out'],
        mv84_dir=fx110['mv84_dir'],
        mv90_results_path=fx110['mv90_results_path'],
        mv92_dir=fx110['mv92_dir'],
        mv94_dir=fx110['mv94_dir'],
        mv104_dir=fx110['mv104_dir'],
        record_path=fx110['record_path'],
        expected_sha256=fx110['expected_sha256'],
    )
    for arm in mv110.MODEL_ARMS:
        rows = []
        for q in man110['queries']:
            pos_set = set(q['pos_eval_idxs'])
            scores = {
                str(i): (9 if c['eval_idx'] in pos_set else 2)
                for i, c in enumerate(q['rerank_candidates'], start=1)
            }
            ranked = [i for i, c in enumerate(q['rerank_candidates'], start=1) if c['eval_idx'] in pos_set][:10]
            rows.append({
                'item_id': q['query_id'],
                'model_arm': arm,
                'status': 'ok',
                'parsed': {
                    'ranked_candidate_ids': ranked,
                    'support_scores': scores,
                    'reason_code': 'direct_support_found' if ranked else 'no_direct_support_in_candidates',
                },
            })
        _write_jsonl(fx110['mv110_out'] / f'rerank_{arm}.jsonl', rows)
    res110 = mv110.evaluate(
        out=fx110['mv110_out'],
        mv84_dir=fx110['mv84_dir'],
        mv90_results_path=fx110['mv90_results_path'],
        mv92_dir=fx110['mv92_dir'],
        mv94_dir=fx110['mv94_dir'],
        mv104_dir=fx110['mv104_dir'],
        record_path=fx110['record_path'],
        expected_sha256=fx110['expected_sha256'],
        bootstrap_draws=10,
    )

    # Build synthetic MV-112 candidates_manifest, oof_xenc_scores, and results
    mv112_dir = root / 'mv112-r313'
    mv112_dir.mkdir(parents=True, exist_ok=True)
    eval_rows, all_docs, fold_of_doc, queries_raw, per_query_fast, evprior_fold_info, _ = (
        mv110._reconstruct_mv104_queries_and_evprior(
            mv84_dir=fx110['mv84_dir'],
            mv90_results_path=fx110['mv90_results_path'],
            mv92_dir=fx110['mv92_dir'],
            mv94_dir=fx110['mv94_dir'],
            mv104_dir=fx110['mv104_dir'],
        )
    )
    queries112_out = []
    oof_queries = {}
    rng = np.random.default_rng(seed + 7)
    for q, q110, fscores in zip(queries_raw, man110['queries'], per_query_fast):
        cand_idxs = q['candidate_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv110.mv104._order_candidates(ev_scores, cand_idxs)
        ev_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, ev_scores)}
        top40_ei = ev_ranked[:min(mv112.TOP_K_XENC, len(ev_ranked))]
        mv110_top20_set = {int(ei) for ei in q110['stage1_top_k_eval_idxs']}
        xenc_cands = [
            {
                'eval_idx': int(ei),
                'doc': eval_rows[ei]['doc'],
                'section': eval_rows[ei]['section'],
                'para_idx': int(eval_rows[ei]['para_idx']),
                'stage1_rank': rank_idx,
                'stage1_oof_score': float(ev_by_ei[ei]),
                'in_mv110_top20': int(ei) in mv110_top20_set,
                'label': 1 if int(ei) in pos_set else 0,
                'text': eval_rows[ei]['text'],
            }
            for rank_idx, ei in enumerate(top40_ei, start=1)
        ]
        queries112_out.append({
            **q,
            'stage1_top_k_eval_idxs': top40_ei,
            'xenc_candidates': xenc_cands,
        })
        oof_queries[q['query_id']] = {
            'fold': int(q['fold']),
            'candidates': [
                {
                    'eval_idx': int(c['eval_idx']),
                    'xenc_logit': float((1.5 if c['label'] == 1 else -1.0) + rng.normal(0.0, 0.2)),
                    'xenc_prob': 0.8 if c['label'] == 1 else 0.2,
                }
                for c in xenc_cands
            ],
        }

    man112 = {
        'row': 'MV-112',
        'gate': 'd112_g07_modernbert_xenc_rescue',
        'freeze_sha256': 'synthetic',
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'n_eval_sentences': len(eval_rows),
        'n_all_eligible': len(queries112_out),
        'n_mv94_b2_slice': sum(1 for q in queries112_out if q['in_mv94_b2_slice']),
        'top_k_xenc': mv112.TOP_K_XENC,
        'top_k_mv110': mv112.TOP_K_MV110,
        'queries': queries112_out,
    }
    _write_json(mv112_dir / 'candidates_manifest.json', man112)
    _write_json(mv112_dir / 'oof_xenc_scores.json', {'queries': oof_queries})

    # Compute exact MV-112 two_layer_evprior_xenc_qwen2m_oof reference figures on synthetic data
    journals_110 = {
        arm: mv110.mv96._load_ok_journal(fx110['mv110_out'] / f'rerank_{arm}.jsonl', f'mv110/rerank_{arm}.jsonl')
        for arm in mv110.MODEL_ARMS
    }
    X112_2m_list = []
    y40_list = []
    q_folds = []
    top40_per_q = []
    s1_per_q = []
    for q, q110 in zip(queries112_out, man110['queries']):
        qid = q['query_id']
        pos_set = set(q['pos_eval_idxs'])
        q_folds.append(int(q['fold']))
        top40_cands = q['xenc_candidates']
        top40_eis = [int(c['eval_idx']) for c in top40_cands]
        ev_by_ei = {int(c['eval_idx']): float(c['stage1_oof_score']) for c in top40_cands}
        top40_per_q.append(top40_eis)
        s1_per_q.append(ev_by_ei)
        top20_cands = q110['rerank_candidates']
        top20_set = {int(c['eval_idx']) for c in top20_cands}
        r_q4 = mv110._rank_single_model_candidates(top20_cands, journals_110['qwen4_35b'][qid])
        r_q38 = mv110._rank_single_model_candidates(top20_cands, journals_110['qwen38_27b'][qid])
        rank_q4 = {ei: r for r, ei in enumerate(r_q4, start=1)}
        rank_q38 = {ei: r for r, ei in enumerate(r_q38, start=1)}
        xenc_by_ei = {int(c['eval_idx']): float(c['xenc_logit']) for c in oof_queries[qid]['candidates']}
        s1_40 = np.asarray([ev_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        xenc_40 = np.asarray([xenc_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        in_top20_40 = np.asarray([1.0 if ei in top20_set else 0.0 for ei in top40_eis], dtype=np.float64)
        q4_rr_40 = np.asarray([(1.0 / float(rank_q4[ei])) if ei in rank_q4 else 0.0 for ei in top40_eis], dtype=np.float64)
        q38_rr_40 = np.asarray([(1.0 / float(rank_q38[ei])) if ei in rank_q38 else 0.0 for ei in top40_eis], dtype=np.float64)
        X112_2m_list.append(np.column_stack([s1_40, xenc_40, in_top20_40, q4_rr_40, q38_rr_40]))
        y40_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top40_eis], dtype=np.float64))

    probs112_per_q, _ = mv110._fit_two_layer_oof(
        X112_2m_list, y40_list, q_folds, arm_name='two_layer_evprior_xenc_qwen2m_oof', n_folds=mv110.N_FOLDS,
    )
    r5_all, ndcg5_all, r5_b2, ndcg5_b2 = [], [], [], []
    for q_idx, (q, probs) in enumerate(zip(queries112_out, probs112_per_q)):
        top40_eis = top40_per_q[q_idx]
        ev_by_ei = s1_per_q[q_idx]
        order = sorted(
            range(len(top40_eis)),
            key=lambda i: (-float(probs[i]), -float(ev_by_ei[top40_eis[i]]), int(top40_eis[i])),
        )
        ranked = [top40_eis[i] for i in order]
        ms = mv112._per_query_metrics_k40(ranked, set(q['pos_eval_idxs']), (q['doc'], q['section']), eval_rows)
        r5_all.append(ms['recall_at_5'])
        ndcg5_all.append(ms['ndcg_at_5'])
        if q['in_mv94_b2_slice']:
            r5_b2.append(ms['recall_at_5'])
            ndcg5_b2.append(ms['ndcg_at_5'])
    res112 = {
        'row': 'MV-112',
        'slices': {
            'all_eligible': {
                'arms': {
                    'two_layer_evprior_xenc_qwen2m_oof': {
                        'recall_at_5': {'figure': float(np.mean(r5_all))},
                        'ndcg_at_5': {'figure': float(np.mean(ndcg5_all))},
                    },
                },
            },
            'mv94_b2_74_slice': {
                'arms': {
                    'two_layer_evprior_xenc_qwen2m_oof': {
                        'recall_at_5': {'figure': float(np.mean(r5_b2)) if r5_b2 else 0.0},
                        'ndcg_at_5': {'figure': float(np.mean(ndcg5_b2)) if ndcg5_b2 else 0.0},
                    },
                },
            },
        },
    }
    _write_json(mv112_dir / 'results.json', res112)

    # Create synthetic v3_units JSONL
    v3_dir = root / 'v3_units'
    v3_dir.mkdir(parents=True, exist_ok=True)
    units_path = v3_dir / 'units-sentence.jsonl'
    _write_jsonl(
        units_path,
        [{'doc_id': r['doc'], 'text': r['text']} for r in eval_rows],
    )

    expected_sha256 = {
        'mv84': {f: _sha256_file(fx110['mv84_dir'] / f) for f in mv119.MV84_PINNED_FILES},
        'mv104': {f: _sha256_file(fx110['mv104_dir'] / f) for f in mv119.MV104_PINNED_FILES},
        'mv110': {f: _sha256_file(fx110['mv110_out'] / f) for f in mv119.MV110_PINNED_FILES},
        'mv112': {f: _sha256_file(mv112_dir / f) for f in mv119.MV112_PINNED_FILES},
        'v3_units': {units_path.name: _sha256_file(units_path)},
    }
    return {
        'mv84_dir': fx110['mv84_dir'],
        'mv104_dir': fx110['mv104_dir'],
        'mv110_dir': fx110['mv110_out'],
        'mv112_dir': mv112_dir,
        'units_path': units_path,
        'mv119_out': mv119_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'all_docs': all_docs,
        'res110': res110,
        'res112': res112,
    }


class TestMV119Ctx40SupportRescue(unittest.TestCase):
    def test_step1_blindness_hashes_11_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv119_fixture(root, opaque_bytes_for_blindness=True)

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv119.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    units_path=fx['units_path'],
                    out=fx['mv119_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = mv119.verify_freeze(
                    out=fx['mv119_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    units_path=fx['units_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertEqual(frz['row'], 'MV-119')
            self.assertEqual(frz['gate'], 'd112_g07_ctx40_support_rescue')
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv119_out'].iterdir()), ['freeze.json'])
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 11)

            # Extra file refusal in Step 1 out dir
            extra = fx['mv119_out'] / 'unexpected.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv119.verify_freeze(
                    out=fx['mv119_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    units_path=fx['units_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            extra.unlink()

            # Upstream tamper refusal (mv112 candidates_manifest.json)
            (fx['mv112_dir'] / 'candidates_manifest.json').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mv119.verify_freeze(
                    out=fx['mv119_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv104_dir=fx['mv104_dir'],
                    mv110_dir=fx['mv110_dir'],
                    mv112_dir=fx['mv112_dir'],
                    units_path=fx['units_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_build_context_symmetric_section_heading_format_and_position_blind_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv119_fixture(root, n_docs=8, sections_per_doc=2, paras_per_sec=4)
            mv119.freeze(
                mv84_dir=fx['mv84_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                units_path=fx['units_path'],
                out=fx['mv119_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man1 = mv119.build_context(
                out=fx['mv119_out'],
                mv84_dir=fx['mv84_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                units_path=fx['units_path'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man2 = mv119.build_context(
                out=fx['mv119_out'],
                mv84_dir=fx['mv84_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                units_path=fx['units_path'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            self.assertEqual(man1['queries'], man2['queries'])
            self.assertGreater(len(man1['queries']), 0)

            audit = man1['context_symmetry_audit']
            self.assertNotIn('n_neighbors_from_query_para', audit)
            self.assertEqual(audit['n_candidates_with_neighbor_context'], 0)
            self.assertTrue(audit['has_neighbor_context_all_false'])
            self.assertTrue(audit['format_template_identical_across_query_and_other_paras'])
            self.assertGreater(audit['n_candidates_same_para_as_query'], 0)
            self.assertGreater(audit['n_candidates_other_paras'], 0)
            self.assertGreaterEqual(audit['general_heading_fallback_rate'], 0.0)
            self.assertLessEqual(audit['general_heading_fallback_rate'], 1.0)
            self.assertTrue(audit['zero_position_or_id_leaks'])

            seen_same_para = False
            seen_other_para = False
            for q in man1['queries']:
                q_para_key = (q['doc'], q['section'], int(q['para_idx']))
                cands = q['ctx40_candidates']
                self.assertGreater(len(cands), 0)
                self.assertLessEqual(len(cands), mv119.TOP_K_CTX40)
                self.assertEqual([c['presentation_id'] for c in cands], list(range(1, len(cands) + 1)))
                prompt = mv119.format_rerank_prompt(q)
                self.assertNotIn('<<CANDIDATE>>', prompt)
                self.assertNotIn('<</CANDIDATE>>', prompt)
                self.assertNotIn('para_idx', prompt)
                self.assertNotIn('eval_idx', prompt)
                self.assertNotIn('stage1_rank', prompt)
                self.assertNotIn('stage1_oof_score', prompt)
                self.assertNotIn(q['doc'], prompt)
                self.assertNotIn(q['section'], prompt)

                for i, c in enumerate(cands, start=1):
                    c_para_key = (c['doc'], c['section'], int(c['para_idx']))
                    if c_para_key == q_para_key:
                        seen_same_para = True
                    else:
                        seen_other_para = True
                    self.assertNotIn('prev_sent', c)
                    self.assertNotIn('next_sent', c)
                    self.assertFalse(c['has_neighbor_context'])
                    self.assertNotIn('<<CANDIDATE>>', c['text'])
                    self.assertNotIn('<</CANDIDATE>>', c['text'])
                    expected_block = f'[{i}] Section: {c["heading"]}\n{c["text"]}'
                    self.assertIn(expected_block, prompt)

            self.assertTrue(seen_same_para)
            self.assertTrue(seen_other_para)

            # Explicit fail-closed format-symmetry checks
            with self.assertRaises(SystemExit):
                mv119.assert_symmetric_candidate_format({
                    'heading': 'Results',
                    'text': 'Sentence.',
                    'has_neighbor_context': True,
                })
            with self.assertRaises(SystemExit):
                mv119.assert_symmetric_candidate_format({
                    'heading': 'Results',
                    'text': 'Sentence.',
                    'prev_sent': 'Neighbor sentence.',
                })
            with self.assertRaises(SystemExit):
                mv119.assert_symmetric_candidate_format({
                    'heading': 'Results',
                    'text': '<<CANDIDATE>> Sentence. <</CANDIDATE>>',
                    'has_neighbor_context': False,
                })

    def test_prompt_max_chars_matches_slow_client_cap(self) -> None:
        self.assertEqual(mv119.PROMPT_MAX_CHARS, slow.PROMPT_MAX_CHARS)
        self.assertEqual(mv119.PROMPT_MAX_CHARS, 32000)

    def test_wratio_fn_returns_none_on_zero_denominator(self) -> None:
        fn_zero_den = mv119._wratio_fn(
            np.asarray([1.0, 2.0], dtype=np.float64),
            np.asarray([0.0, 0.0], dtype=np.float64),
        )
        self.assertIsNone(fn_zero_den(np.asarray([1.0, 1.0], dtype=np.float64)))

        fn_zero_w = mv119._wratio_fn(
            np.asarray([1.0, 2.0], dtype=np.float64),
            np.asarray([2.0, 2.0], dtype=np.float64),
        )
        self.assertIsNone(fn_zero_w(np.asarray([0.0, 0.0], dtype=np.float64)))
        self.assertAlmostEqual(fn_zero_w(np.asarray([1.0, 1.0], dtype=np.float64)), 0.75)

    def test_sanitize_heading_strips_repeated_numeric_prefixes(self) -> None:
        self.assertEqual(mv119._sanitize_heading_position_blind('1.2.3 4 Results'), 'Results')
        self.assertEqual(mv119._sanitize_heading_position_blind('Section 2.1 - 3.4: Methods'), 'Methods')
        self.assertEqual(mv119._sanitize_heading_position_blind('1.2.3 4'), 'General')
        self.assertEqual(mv119._sanitize_heading_position_blind('   '), 'General')
        self.assertEqual(mv119._sanitize_heading_position_blind(None), 'General')

    def test_d089_unload_command_escapes_dot_in_qwen38_model_name(self) -> None:
        cmd = mv119.build_d089_unload_command('qwen38_27b', model_id='c0.qwen3.8-27b-hq')
        proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('re.escape', cmd)
        self.assertNotIn('llm=(c[02]\\.)?${base}', cmd)

        # Execute the exact escaped grep matcher against synthetic gq status lines
        check_script = (
            'base="${1#c[02].}"; '
            f'esc=$({shlex.quote(sys.executable)} -c "import re, sys; print(re.escape(sys.argv[1]))" "$base"); '
            'printf "llm=qwen3.8-27b-hq \\nllm=c0.qwen3.8-27b-hq \\nllm=qwen3X8-27b-hq \\n'
            'llm=qwen3.8-27b-hq->c2.qwen3.8-27b-hq \\n" | '
            'grep -cE "llm=(c[02]\\.)?${esc}(->c[02]\\.${esc})?( |$)"'
        )
        run_match = subprocess.run(
            ['bash', '-c', check_script, '_', 'c0.qwen3.8-27b-hq'],
            capture_output=True,
            text=True,
        )
        self.assertEqual(run_match.returncode, 0, run_match.stderr)
        self.assertEqual(run_match.stdout.strip(), '3')

    def test_dynamic_per_query_enum_json_schema_and_validation(self) -> None:
        schema40 = mv119.build_rerank_json_schema(40)
        item_props = schema40['schema']['properties']['ranked_supports']['items']['properties']
        self.assertEqual(item_props['candidate_id']['enum'], list(range(1, 41)))
        self.assertEqual(schema40['schema']['properties']['ranked_supports']['maxItems'], 10)

        schema7 = mv119.build_rerank_json_schema(7)
        item_props7 = schema7['schema']['properties']['ranked_supports']['items']['properties']
        self.assertEqual(item_props7['candidate_id']['enum'], list(range(1, 8)))
        self.assertEqual(schema7['schema']['properties']['ranked_supports']['maxItems'], 7)

        valid = {
            'ranked_supports': [
                {'candidate_id': 3, 'support_score': 0.95},
                {'candidate_id': 1, 'support_score': 0.4},
            ],
            'reason_code': 'direct_support_found',
        }
        parsed = mv119.validate_rerank_response(valid, 7)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed['ranked_supports'][0]['candidate_id'], 3)
        self.assertAlmostEqual(parsed['ranked_supports'][0]['support_score'], 0.95)

        # Invalid cases: out-of-range ID, duplicate ID, bool, NaN, score > 1, >10 items, bad reason_code
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [{'candidate_id': 8, 'support_score': 0.5}],
            'reason_code': 'direct_support_found',
        }, 7))
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [
                {'candidate_id': 2, 'support_score': 0.8},
                {'candidate_id': 2, 'support_score': 0.6},
            ],
            'reason_code': 'direct_support_found',
        }, 7))
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [{'candidate_id': True, 'support_score': 0.5}],
            'reason_code': 'direct_support_found',
        }, 7))
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [{'candidate_id': 1, 'support_score': float('nan')}],
            'reason_code': 'direct_support_found',
        }, 7))
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [{'candidate_id': 1, 'support_score': 1.2}],
            'reason_code': 'direct_support_found',
        }, 7))
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [{'candidate_id': i, 'support_score': 0.5} for i in range(1, 12)],
            'reason_code': 'direct_support_found',
        }, 20))
        self.assertIsNone(mv119.validate_rerank_response({
            'ranked_supports': [],
            'reason_code': 'invented_code',
        }, 7))

    def test_end_to_end_build_context_mocked_rerank_and_evaluate_with_parity_and_r21_40(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv119_fixture(root, n_docs=8, sections_per_doc=2, paras_per_sec=4)
            mv119.freeze(
                mv84_dir=fx['mv84_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                units_path=fx['units_path'],
                out=fx['mv119_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man = mv119.build_context(
                out=fx['mv119_out'],
                mv84_dir=fx['mv84_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                units_path=fx['units_path'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # Loopback mock server emitting <think>...</think> + valid schema JSON
            req_count = {'n': 0}

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    return

                def do_POST(self) -> None:
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(length).decode('utf-8'))
                    req_count['n'] += 1
                    schema = (body.get('response_format') or {}).get('json_schema') or {}
                    enum_ids = (
                        schema.get('schema', {})
                        .get('properties', {})
                        .get('ranked_supports', {})
                        .get('items', {})
                        .get('properties', {})
                        .get('candidate_id', {})
                        .get('enum')
                    )
                    assert isinstance(enum_ids, list) and len(enum_ids) >= 1
                    top_ids = enum_ids[:min(5, len(enum_ids))]
                    payload = {
                        'ranked_supports': [
                            {'candidate_id': cid, 'support_score': round(0.95 - 0.1 * idx, 3)}
                            for idx, cid in enumerate(top_ids)
                        ],
                        'reason_code': 'direct_support_found',
                    }
                    content = f'<think>checking candidate context</think>\n{json.dumps(payload)}'
                    resp = {
                        'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}],
                    }
                    raw = json.dumps(resp).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base_url = f'http://127.0.0.1:{port}'
                for arm in mv119.MODEL_ARMS:
                    summ = mv119.rerank(
                        model_arm=arm,
                        out=fx['mv119_out'],
                        mv84_dir=fx['mv84_dir'],
                        mv104_dir=fx['mv104_dir'],
                        mv110_dir=fx['mv110_dir'],
                        mv112_dir=fx['mv112_dir'],
                        units_path=fx['units_path'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url=base_url,
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertTrue(summ['smoke_ok'])
                    self.assertEqual(summ['counters']['items_ok'], len(man['queries']))
                    self.assertEqual(summ['counters']['items_failed'], 0)
                    self.assertTrue((fx['mv119_out'] / f'ctx40_rerank_{arm}.jsonl').is_file())
                    self.assertTrue((fx['mv119_out'] / f'rerank_summary_{arm}.json').is_file())
            finally:
                srv.shutdown()
                srv.server_close()

            res = mv119.evaluate(
                out=fx['mv119_out'],
                mv84_dir=fx['mv84_dir'],
                mv104_dir=fx['mv104_dir'],
                mv110_dir=fx['mv110_dir'],
                mv112_dir=fx['mv112_dir'],
                units_path=fx['units_path'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=10,
            )
            self.assertTrue(res['mv104_parity']['ok'])
            self.assertLessEqual(res['mv104_parity']['max_abs_diff'], mv119.PARITY_ATOL)
            self.assertTrue(res['mv110_parity']['ok'])
            self.assertLessEqual(res['mv110_parity']['max_abs_diff'], mv119.PARITY_ATOL)
            self.assertTrue(res['mv112_parity']['ok'])
            self.assertLessEqual(res['mv112_parity']['max_abs_diff'], mv119.PARITY_ATOL)

            for sl_name in ('all_eligible', 'mv94_b2_74_slice'):
                sl = res['slices'][sl_name]
                for arm in mv119.ALL_ARMS:
                    self.assertIn(arm, sl['arms'])
                    for mk in mv119.METRIC_KEYS:
                        self.assertIn(mk, sl['arms'][arm])
                self.assertIn('two_layer_ctx40_plus_mv110_2m_oof', sl['arms'])
                self.assertIn('ctx40_rerank_2m_qwen_minus_mv110_evprior_rerank_2m_qwen', sl['deltas'])

            self.assertEqual(
                set(res['verdicts'].keys()),
                {
                    'g07_2_ctx40_rescue_bar_verdict',
                    'g07_2_ctx40_vs_bare_top20_verdict',
                    'g07_2_ctx40_b2_slice_verdict',
                },
            )

            # Verify D-089 unload commands pass bash -n
            for arm in mv119.MODEL_ARMS:
                cmd = mv119.build_d089_unload_command(arm, out=fx['mv119_out'])
                proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_evaluate_verdicts_all_3_axes_and_fail_closed(self) -> None:
        def _mk_slices(
            *,
            r5_fig: float | object = 0.65,
            r5_lo: float | object = 0.60,
            d_mv110_lo: float | object = -0.01,
            d_mv112_lo: float | object = -0.01,
            d_bare_lo: float | object = -0.01,
            b2_fig: float | object = 0.70,
        ) -> dict:
            return {
                'all_eligible': {
                    'arms': {
                        arm: {'recall_at_5': {'figure': r5_fig, 'ci_lo': r5_lo}}
                        for arm in mv119.PRIMARY_ARMS
                    },
                    'deltas': {
                        'two_layer_ctx40_2m_oof_minus_mv110_two_layer_evprior_qwen38_oof': {
                            'recall_at_5': {'ci_lo': d_mv110_lo},
                        },
                        'two_layer_ctx40_2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof': {
                            'recall_at_5': {'ci_lo': d_mv112_lo},
                        },
                        'ctx40_rerank_2m_qwen_minus_mv110_evprior_rerank_2m_qwen': {
                            'recall_at_5': {'ci_lo': d_bare_lo},
                        },
                    },
                },
                'mv94_b2_74_slice': {
                    'arms': {
                        arm: {'recall_at_5': {'figure': b2_fig, 'ci_lo': 0.50}}
                        for arm in mv119.PRIMARY_ARMS
                    },
                },
            }

        # 1. Rescues bar + beats bare top-20 + clears B2
        v = mv119.evaluate_verdicts(_mk_slices(
            r5_fig=0.81, r5_lo=0.76, d_mv110_lo=0.05, d_mv112_lo=0.04, d_bare_lo=0.03, b2_fig=0.82,
        ))
        self.assertEqual(v['g07_2_ctx40_rescue_bar_verdict'], 'rescues_g07_2_bar')
        self.assertEqual(v['g07_2_ctx40_vs_bare_top20_verdict'], 'ctx40_beats_bare_top20_significantly')
        self.assertEqual(v['g07_2_ctx40_b2_slice_verdict'], 'b2_slice_clears_g07_2_bar')

        # 2. Beats BOTH MV-110 and MV-112 below bar
        v2 = mv119.evaluate_verdicts(_mk_slices(
            r5_fig=0.76, r5_lo=0.70, d_mv110_lo=0.02, d_mv112_lo=0.01, d_bare_lo=0.0, b2_fig=0.79,
        ))
        self.assertEqual(v2['g07_2_ctx40_rescue_bar_verdict'], 'beats_mv110_and_mv112_below_bar')
        self.assertEqual(v2['g07_2_ctx40_vs_bare_top20_verdict'], 'ctx40_neutral_or_worse_than_bare_top20')
        self.assertEqual(v2['g07_2_ctx40_b2_slice_verdict'], 'b2_slice_below_g07_2_bar')

        # 3. Beats MV-110 ONLY (not MV-112) -> no_gain_over_mv110_and_mv112
        v3 = mv119.evaluate_verdicts(_mk_slices(
            r5_fig=0.72, r5_lo=0.66, d_mv110_lo=0.02, d_mv112_lo=-0.005, d_bare_lo=-0.02, b2_fig=0.75,
        ))
        self.assertEqual(v3['g07_2_ctx40_rescue_bar_verdict'], 'no_gain_over_mv110_and_mv112')

        # 4. Fail-closed on None, NaN, inf, -inf, True, False
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            vb = mv119.evaluate_verdicts(_mk_slices(
                r5_fig=bad, r5_lo=bad, d_mv110_lo=bad, d_mv112_lo=bad, d_bare_lo=bad, b2_fig=bad,
            ))
            self.assertEqual(vb['g07_2_ctx40_rescue_bar_verdict'], 'no_gain_over_mv110_and_mv112')
            self.assertEqual(vb['g07_2_ctx40_vs_bare_top20_verdict'], 'ctx40_neutral_or_worse_than_bare_top20')
            self.assertEqual(vb['g07_2_ctx40_b2_slice_verdict'], 'b2_slice_below_g07_2_bar')


if __name__ == '__main__':
    unittest.main()
