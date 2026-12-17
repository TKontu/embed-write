"""Tests for MV-109 Step 1: D-112 G-06 Register-Fit Rescue (MV-84-Init ModernBERT-large + Cross-Model Local-LLM Judge)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_g06_register_fit_rescue as mod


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


def _write_dummy_upstream(root: Path) -> dict[str, Path]:
    """Create unparseable raw-byte upstream files to verify strict Step-1 blindness."""
    mv84 = root / 'mv84'
    mv106_dir = root / 'mv106'
    model_dir = root / 'modernbert_large'
    for d in (mv84, mv106_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)
    for fname in mod.MV84_PINNED_FILES:
        p = mv84 / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'UNPARSEABLE_RAW_MV84_{fname}'.encode('utf-8'))
    for fname in mod.MV106_PINNED_FILES:
        (mv106_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV106_{fname}'.encode('utf-8'))
    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        (model_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MB_{fname}'.encode('utf-8'))
    return {
        'mv84_dir': mv84,
        'mv106_dir': mv106_dir,
        'model_dir': model_dir,
    }


def _build_synthetic_mv106_fixture(root: Path, *, n_docs: int = 10, pairs_per_doc: int = 4, dim: int = 16) -> dict:
    """Build a complete synthetic MV-84 + MV-106 + ModernBERT-large fixture for Step-2 judge/evaluate tests."""
    rng = np.random.default_rng(109999)
    mv84 = root / 'mv84'
    mv106_dir = root / 'mv106'
    model_dir = root / 'modernbert_large'
    for d in (mv84, mv106_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    # MV-84 files
    plan = {'heads': {'role': {'classes': ROLES_9}, 'marks': {}}}
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    table_lines: list[str] = []
    for d_idx in range(n_docs):
        doc_id = f'synth_doc_{d_idx:02d}'
        fold = d_idx % 5
        for s_idx in range(pairs_per_doc):
            table_lines.append(json.dumps({
                'doc': doc_id,
                'section': f'sec_{d_idx:02d}_0',
                'sentence': s_idx,
                'fold': fold,
            }))
    (mv84 / 'table_compat.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    for f in range(5):
        fdir = mv84 / f'fold-{f}'
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.safetensors').write_bytes(f'SYNTH_CKPT_{f}'.encode('utf-8'))
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.json').write_text(json.dumps({
            'fold': f, 'arm': 'shared', 'seed': mod.MV84_INIT_SEED,
        }), encoding='utf-8')

    # ModernBERT-large dummy files
    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        (model_dir / fname).write_bytes(f'SYNTH_MB_{fname}'.encode('utf-8'))

    # MV-106 pairs, rewrites, embeddings, and exact MV-106 results.json
    n_total = n_docs * pairs_per_doc
    substantive = ROLES_9[:8]
    style_dir = rng.normal(size=dim)
    style_dir /= np.linalg.norm(style_dir)

    doc_ids_all = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    doc_topics = {}
    doc_mean_bge = np.zeros((n_docs, dim), dtype=np.float32)
    for d_idx, doc_id in enumerate(doc_ids_all):
        tv = rng.normal(size=dim)
        tv /= np.linalg.norm(tv)
        doc_topics[doc_id] = tv
        doc_mean_bge[d_idx] = tv.astype(np.float32)

    items = []
    q4_rows = []
    q38_rows = []
    orig_vecs = np.zeros((n_total, dim), dtype=np.float32)
    q4_vecs = np.zeros((n_total, dim), dtype=np.float32)
    q38_vecs = np.zeros((n_total, dim), dtype=np.float32)
    q4_mask = np.ones(n_total, dtype=bool)
    q38_mask = np.ones(n_total, dtype=bool)
    orig_rg04 = np.zeros((n_total, 5), dtype=np.float32)
    q4_rg04 = np.zeros((n_total, 5), dtype=np.float32)
    q38_rg04 = np.zeros((n_total, 5), dtype=np.float32)

    idx = 0
    for d_idx, doc_id in enumerate(doc_ids_all):
        fold = d_idx % 5
        tv = doc_topics[doc_id]
        for s_idx in range(pairs_per_doc):
            iid = f'mv106_{idx:04d}'
            role = substantive[idx % len(substantive)]
            orig_txt = (
                f'Experimental measurements at station {idx + 1} recorded a 12.5 percent gain '
                f'in thermal conductivity under controlled cyclic pressure.'
            )
            q4_txt = (
                f'In general, this generic summary notes that station {idx + 1} saw a 12.5 percent '
                f'improvement in thermal conductivity during cyclic pressure testing.'
            )
            q38_txt = (
                f'Overall, this plain default overview states that station {idx + 1} achieved a '
                f'12.5 percent increase in thermal conductivity under cyclic pressure.'
            )
            items.append({
                'item_id': iid,
                'eval_idx': idx,
                'doc_id': doc_id,
                'fold': fold,
                'section_id': f'sec_{d_idx:02d}_0',
                'sent_idx': s_idx,
                'mv84_role': role,
                'mv84_role_prob': 0.9,
                'word_count': len(orig_txt.split()),
                'original_text': orig_txt,
            })
            # Drop the very last item from qwen4 to test n_both_valid filtering (< n_total)
            is_valid_q4 = idx != (n_total - 1)
            q4_mask[idx] = is_valid_q4
            q4_rows.append({
                'item_id': iid,
                'model_arm': 'qwen4_35b',
                'status': 'ok',
                'rewritten_sentence': q4_txt if is_valid_q4 else orig_txt,
                'valid_content_preserved': is_valid_q4,
            })
            q38_rows.append({
                'item_id': iid,
                'model_arm': 'qwen38_27b',
                'status': 'ok',
                'rewritten_sentence': q38_txt,
                'valid_content_preserved': True,
            })

            noise = rng.normal(scale=0.15, size=dim)
            v_orig = tv + noise - 0.35 * style_dir
            v_q4 = tv + noise + 0.35 * style_dir + rng.normal(scale=0.05, size=dim)
            v_q38 = tv + noise + 0.30 * style_dir + rng.normal(scale=0.05, size=dim)
            orig_vecs[idx] = (v_orig / np.linalg.norm(v_orig)).astype(np.float32)
            q4_vecs[idx] = (v_q4 / np.linalg.norm(v_q4)).astype(np.float32)
            q38_vecs[idx] = (v_q38 / np.linalg.norm(v_q38)).astype(np.float32)
            orig_rg04[idx] = np.asarray(mv106._rg04_vector(orig_txt), dtype=np.float32)
            q4_rg04[idx] = np.asarray(mv106._rg04_vector(q4_txt), dtype=np.float32)
            q38_rg04[idx] = np.asarray(mv106._rg04_vector(q38_txt), dtype=np.float32)
            idx += 1

    (mv106_dir / 'freeze.json').write_text(json.dumps({'row': 'MV-106', 'ok': True}), encoding='utf-8')
    (mv106_dir / 'pairs_manifest.json').write_text(json.dumps({
        'row': 'MV-106',
        'substantive_roles': substantive,
        'items': items,
    }), encoding='utf-8')
    (mv106_dir / 'rewrites_qwen4_35b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in q4_rows) + '\n', encoding='utf-8',
    )
    (mv106_dir / 'rewrites_qwen38_27b.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in q38_rows) + '\n', encoding='utf-8',
    )
    np.savez(
        mv106_dir / 'rewrite_embeddings.npz',
        orig_vecs=orig_vecs,
        qwen4_vecs=q4_vecs,
        qwen38_vecs=q38_vecs,
        qwen4_valid_mask=q4_mask,
        qwen38_valid_mask=q38_mask,
        doc_mean_bge_vecs=doc_mean_bge,
        doc_ids=np.asarray(doc_ids_all),
        item_ids=np.asarray([it['item_id'] for it in items]),
        eval_idxs=np.asarray([it['eval_idx'] for it in items], dtype=np.int64),
        orig_rg04=orig_rg04,
        qwen4_rg04=q4_rg04,
        qwen38_rg04=q38_rg04,
    )

    # Compute exact MV-106 results.json for parity lock
    both_mask = q4_mask & q38_mask
    sel_idx = np.where(both_mask)[0]
    sel_items = [items[i] for i in sel_idx]
    doc_to_mean = {d: doc_mean_bge[i].astype(np.float64) for i, d in enumerate(doc_ids_all)}
    item_docs = [str(it['doc_id']) for it in sel_items]
    roles = [str(it['mv84_role']) for it in sel_items]
    folds = np.asarray([int(it['fold']) for it in sel_items], dtype=np.int64)
    mu_per_item = np.asarray([doc_to_mean[d] for d in item_docs], dtype=np.float64)
    orig_unit = mv106._l2_normalize_rows(orig_vecs[sel_idx].astype(np.float64))
    mu_unit = mv106._l2_normalize_rows(mu_per_item)
    topic_cos = np.sum(orig_unit * mu_unit, axis=1)

    all_scores = mv106._score_all_arms_oof(
        orig_vecs[sel_idx].astype(np.float64),
        q4_vecs[sel_idx].astype(np.float64),
        q38_vecs[sel_idx].astype(np.float64),
        mu_per_item,
        orig_rg04[sel_idx].astype(np.float64),
        q4_rg04[sel_idx].astype(np.float64),
        q38_rg04[sel_idx].astype(np.float64),
        roles, folds, item_docs,
        n_folds=5,
    )
    boot_w = mv106._build_doc_boot_weights(item_docs, sorted(set(item_docs)), 20, mv106.BOOT_SEED)
    same_q4, raw_sq4 = mv106._evaluate_regime_single(all_scores['same_qwen4'], topic_cos, boot_w)
    same_q38, raw_sq38 = mv106._evaluate_regime_single(all_scores['same_qwen38'], topic_cos, boot_w)
    cross_4_38, raw_c438 = mv106._evaluate_regime_single(all_scores['cross_qwen4_to_qwen38'], topic_cos, boot_w)
    cross_38_4, raw_c384 = mv106._evaluate_regime_single(all_scores['cross_qwen38_to_qwen4'], topic_cos, boot_w)
    pooled_same = mv106._evaluate_pooled_regime(raw_sq4, raw_sq38)
    pooled_cross = mv106._evaluate_pooled_regime(raw_c438, raw_c384)
    mv106_results = {
        'row': 'MV-106',
        'n_both_valid': int(len(sel_items)),
        'n_docs': len(set(item_docs)),
        'same_qwen4': same_q4,
        'same_qwen38': same_q38,
        'pooled_same_generator': pooled_same,
        'cross_qwen4_to_qwen38': cross_4_38,
        'cross_qwen38_to_qwen4': cross_38_4,
        'pooled_cross_generator': pooled_cross,
    }
    (mv106_dir / 'results.json').write_text(json.dumps(mv106_results), encoding='utf-8')

    return {
        'mv84_dir': mv84,
        'mv106_dir': mv106_dir,
        'model_dir': model_dir,
        'n_both_valid': int(len(sel_items)),
        'sel_items': sel_items,
        'topic_cos': topic_cos,
    }


def _make_loopback_judge_server():
    """Start an offline loopback OpenAI-compatible server for cross-model register judging."""
    captured_prompts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            msgs = body.get('messages', [])
            user_msg = msgs[-1]['content'] if msgs else ''
            captured_prompts.append(user_msg)
            low = user_msg.lower()
            if 'generic summary' in low or 'plain default overview' in low:
                payload = {
                    'register_fit_score': 2,
                    'off_register_flag': True,
                    'reason_code': 'generic_llm_phrasing',
                }
            else:
                payload = {
                    'register_fit_score': 9,
                    'off_register_flag': False,
                    'reason_code': 'authentic_technical_prose',
                }
            content = f'<think>evaluating prose register carefully</think>\n{json.dumps(payload)}'
            resp = {
                'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}],
            }
            raw = json.dumps(resp).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = HTTPServer(('127.0.0.1', 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f'http://127.0.0.1:{port}/v1', captured_prompts


def _metric_box(fig, lo=None, hi=None):
    return {'figure': fig, 'ci_lo': lo, 'ci_hi': hi, 'n_boot': 2000}


def _make_verdict_inputs(
    *,
    arm_rocs: dict[str, tuple[object, object]],
    arm_r_topics: dict[str, object] | None = None,
    deltas_vs_mv106: dict[str, tuple[object, object]] | None = None,
    delta_slow_minus_fast: tuple[object, object] = (0.0, -0.02),
    latency: dict | None = None,
) -> tuple[dict, dict]:
    arm_r_topics = arm_r_topics or {}
    deltas_vs_mv106 = deltas_vs_mv106 or {}
    arms = {}
    for arm in mod.EVAL_ARMS:
        fig, lo = arm_rocs.get(arm, (0.60, 0.55))
        rt = arm_r_topics.get(arm, 0.10)
        arms[arm] = {
            'roc_auc': _metric_box(fig, lo, 0.99),
            'pr_auc': _metric_box(fig, lo, 0.99),
            'within_pair_accuracy': _metric_box(0.75, 0.70, 0.80),
            'mean_score_gap': _metric_box(0.10, 0.05, 0.15),
            'abs_pearson_r_with_topic_cosine': _metric_box(rt, 0.01, 0.20),
        }
    paired_diffs = {}
    for arm in mod.MV109_ARMS:
        key = f'{arm}_minus_mv106_bge_doc_centred_logreg_oof'
        df, dlo = deltas_vs_mv106.get(arm, (0.0, -0.02))
        paired_diffs[key] = {'delta_roc_auc': _metric_box(df, dlo, 0.10)}
    sf_fig, sf_lo = delta_slow_minus_fast
    paired_diffs['mv109_llm_cross_model_judge_minus_mv109_modernbert_large_oof'] = {
        'delta_roc_auc': _metric_box(sf_fig, sf_lo, 0.10),
    }
    pooled_cross = {'arms': arms, 'paired_diffs': paired_diffs}
    lat = {'median_ms': 12.5, 'p95_ms': 18.2, 'peak_vram_mb': 1500.0} if latency is None else latency
    return pooled_cross, lat


class TestMV109RegisterFitRescue(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'mv109-out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    mv84_dir=up['mv84_dir'],
                    mv106_dir=up['mv106_dir'],
                    model_dir=up['model_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=None,
                )
                ver = mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv106_dir=up['mv106_dir'],
                    model_dir=up['model_dir'],
                    record_path=rec,
                    expected_sha256=None,
                )

            self.assertEqual(frz['row'], 'MV-109')
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])
            self.assertEqual(len(frz['upstream_sha256']['mv84']), len(mod.MV84_PINNED_FILES))
            self.assertEqual(len(frz['upstream_sha256']['mv106']), len(mod.MV106_PINNED_FILES))
            self.assertEqual(len(frz['upstream_sha256']['modernbert_large']), len(mod.MODERNBERT_LARGE_PINNED_FILES))

            # Extra Step-2 file must be refused in Step-1 verify-freeze
            (out / 'results.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out, mv84_dir=up['mv84_dir'], mv106_dir=up['mv106_dir'],
                    model_dir=up['model_dir'], record_path=rec, expected_sha256=None,
                )
            # Allowed when allow_step2_outputs=True
            ver2 = mod.verify_freeze(
                out=out, mv84_dir=up['mv84_dir'], mv106_dir=up['mv106_dir'],
                model_dir=up['model_dir'], record_path=rec, expected_sha256=None,
                allow_step2_outputs=True,
            )
            self.assertTrue(ver2['ok'])
            (out / 'results.json').unlink()

            # Tampering an upstream file must fail closed
            (up['mv106_dir'] / 'results.json').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out, mv84_dir=up['mv84_dir'], mv106_dir=up['mv106_dir'],
                    model_dir=up['model_dir'], record_path=rec, expected_sha256=None,
                )

    def test_mv84_fold_key_loading_and_zero_leakage_split(self):
        # Exact 170/170 encoder keys check, ignoring heads.*
        expected_keys = {f'layers.{i}.weight' for i in range(mod.EXPECTED_MV84_ENCODER_KEYS_COUNT)}
        raw_state = {f'encoder.{k}': i for i, k in enumerate(sorted(expected_keys))}
        raw_state['heads.role.weight'] = 1
        raw_state['heads.role.bias'] = 2

        enc_state, ignored = mod.extract_mv84_encoder_state_dict(
            raw_state, expected_keys, expected_key_count=mod.EXPECTED_MV84_ENCODER_KEYS_COUNT,
        )
        self.assertEqual(len(enc_state), 170)
        self.assertEqual(ignored, ['heads.role.bias', 'heads.role.weight'])

        # Missing 1 key -> fail closed
        bad_missing = dict(raw_state)
        del bad_missing['encoder.layers.0.weight']
        with self.assertRaises(SystemExit):
            mod.extract_mv84_encoder_state_dict(
                bad_missing, expected_keys, expected_key_count=mod.EXPECTED_MV84_ENCODER_KEYS_COUNT,
            )

        # Unexpected non-encoder/non-head key -> fail closed
        bad_extra = dict(raw_state)
        bad_extra['rogue.weight'] = 99
        with self.assertRaises(SystemExit):
            mod.extract_mv84_encoder_state_dict(
                bad_extra, expected_keys, expected_key_count=mod.EXPECTED_MV84_ENCODER_KEYS_COUNT,
            )

        # Wrong count (169 vs 170) -> fail closed
        sub_keys = set(list(expected_keys)[:169])
        sub_state = {f'encoder.{k}': 1 for k in sub_keys}
        with self.assertRaises(SystemExit):
            mod.extract_mv84_encoder_state_dict(
                sub_state, sub_keys, expected_key_count=mod.EXPECTED_MV84_ENCODER_KEYS_COUNT,
            )

        # Fold-match & zero-leakage check
        mv84_folds = {f'doc_{i}': i % 5 for i in range(10)}
        tr_docs = [d for d, f in mv84_folds.items() if f != 0]
        va_docs = [d for d, f in mv84_folds.items() if f == 0]
        meta = {'fold': 0, 'arm': 'shared', 'seed': mod.MV84_INIT_SEED}
        mod.assert_mv84_fold_match(0, tr_docs, va_docs, mv84_folds, ckpt_meta=meta)

        # Leaking a val doc into train -> fail closed
        with self.assertRaises(SystemExit):
            mod.assert_mv84_fold_match(0, tr_docs + [va_docs[0]], va_docs, mv84_folds, ckpt_meta=meta)

        # Wrong checkpoint fold -> fail closed
        with self.assertRaises(SystemExit):
            mod.assert_mv84_fold_match(0, tr_docs, va_docs, mv84_folds, ckpt_meta={'fold': 1, 'arm': 'shared', 'seed': mod.MV84_INIT_SEED})

        # Cross-model judge separation (zero self-judging)
        mod.assert_cross_model_judge_separation('qwen4_on_qwen38')
        mod.assert_cross_model_judge_separation('qwen38_on_qwen4')
        with self.assertRaises(SystemExit):
            mod.assert_cross_model_judge_separation('qwen4_on_qwen4')

    def test_loopback_cross_model_judge_gq_guard_resume_and_d089_unload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_mv106_fixture(root, n_docs=10, pairs_per_doc=2, dim=12)
            out = root / 'mv109-out'
            rec = root / 'prereg.json'
            mod.freeze(
                mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                out=out, record_path=rec, expected_sha256=None,
            )

            server, base_url, captured = _make_loopback_judge_server()
            try:
                # Strict GQ_LEASE / GQ_MODEL guard when allow_loopback_test=False
                with mock.patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(SystemExit):
                        mod.judge(
                            'qwen4_on_qwen38', out=out, mv84_dir=fx['mv84_dir'],
                            mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                            record_path=rec, expected_sha256=None,
                            base_url=base_url, allow_loopback_test=False,
                        )
                with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease123', 'GQ_MODEL': 'qwen3.8-27b-hq'}, clear=True):
                    with self.assertRaises(SystemExit):
                        mod.judge(
                            'qwen4_on_qwen38', out=out, mv84_dir=fx['mv84_dir'],
                            mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                            record_path=rec, expected_sha256=None,
                            base_url=base_url, allow_loopback_test=False,
                        )

                # Live loopback cross-model run
                s1 = mod.judge(
                    'qwen4_on_qwen38', out=out, mv84_dir=fx['mv84_dir'],
                    mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                    record_path=rec, expected_sha256=None,
                    base_url=base_url, allow_loopback_test=True, backoff_base=0.0,
                )
                expected_n = fx['n_both_valid'] * 2
                self.assertTrue(s1['smoke_ok'])
                self.assertEqual(s1['n_total'], expected_n)
                self.assertEqual(s1['n_ok'], expected_n)
                self.assertEqual(s1['n_failed'], 0)
                self.assertEqual(s1['requests_sent'], expected_n + 2)  # 2 smoke + all items
                self.assertEqual(s1['target_generator'], 'qwen38')

                # Blindness check: zero doc_id / section_id / item_id / generator leakage in prompts
                for prm in captured:
                    self.assertNotIn('synth_doc_', prm)
                    self.assertNotIn('sec_', prm)
                    self.assertNotIn('mv106_', prm)
                    self.assertNotIn('qwen', prm.lower())

                # Resume: second run skips all already-ok items with 0 requests
                s2 = mod.judge(
                    'qwen4_on_qwen38', out=out, mv84_dir=fx['mv84_dir'],
                    mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                    record_path=rec, expected_sha256=None,
                    base_url=base_url, allow_loopback_test=True, backoff_base=0.0,
                )
                self.assertEqual(s2['queried_this_run'], 0)
                self.assertEqual(s2['items_skipped_resume'], expected_n)
                self.assertEqual(s2['requests_sent'], 0)
            finally:
                server.shutdown()
                server.server_close()

            # Schema validation rejects bool, out-of-range, invalid reason_code
            self.assertIsNone(mod.validate_judge_schema({'register_fit_score': True, 'off_register_flag': False, 'reason_code': 'authentic_technical_prose'}))
            self.assertIsNone(mod.validate_judge_schema({'register_fit_score': 11, 'off_register_flag': False, 'reason_code': 'authentic_technical_prose'}))
            self.assertIsNone(mod.validate_judge_schema({'register_fit_score': 5, 'off_register_flag': 'no', 'reason_code': 'authentic_technical_prose'}))
            self.assertIsNone(mod.validate_judge_schema({'register_fit_score': 5, 'off_register_flag': False, 'reason_code': 'unknown_code'}))
            valid_j = mod.validate_judge_schema({'register_fit_score': 3, 'off_register_flag': True, 'reason_code': 'generic_llm_phrasing'})
            self.assertIsNotNone(valid_j)
            self.assertAlmostEqual(valid_j['off_register_score'], 0.7, places=12)

            # D-089 unload commands
            for jarm in mod.JUDGE_ARMS:
                cmd = mod.build_d089_unload_command(jarm, out=out)
                self.assertIn('/work/gpuqueue/bin/gq run -c llm=', cmd)
                self.assertIn('/api/models/unload/', cmd)
                self.assertIn('c[02]', cmd)
            with self.assertRaises(SystemExit):
                mod.build_d089_unload_command('bad_arm', out=out)

    def test_synthetic_evaluate_parity_guard_and_topic_confound(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_mv106_fixture(root, n_docs=10, pairs_per_doc=4, dim=12)
            out = root / 'mv109-out'
            rec = root / 'prereg.json'
            ver = mod.freeze(
                mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                out=out, record_path=rec, expected_sha256=None,
            )
            frz_sha = mod.verify_freeze(
                out=out, mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'],
                model_dir=fx['model_dir'], record_path=rec, expected_sha256=None,
            )['freeze_sha256']

            # Run both cross-model judge arms on loopback server
            server, base_url, _ = _make_loopback_judge_server()
            try:
                for jarm in mod.JUDGE_ARMS:
                    mod.judge(
                        jarm, out=out, mv84_dir=fx['mv84_dir'],
                        mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                        record_path=rec, expected_sha256=None,
                        base_url=base_url, allow_loopback_test=True, backoff_base=0.0,
                    )
            finally:
                server.shutdown()
                server.server_close()

            # Create synthetic ModernBERT OOF predictions + fit_summary + latency
            n = fx['n_both_valid']
            rng = np.random.default_rng(109777)
            item_ids = np.asarray([it['item_id'] for it in fx['sel_items']])
            folds = np.asarray([int(it['fold']) for it in fx['sel_items']], dtype=np.int64)
            doc_ids = np.asarray([str(it['doc_id']) for it in fx['sel_items']])
            q4_orig_l = rng.normal(-1.5, 0.5, size=n)
            q4_q4_l = rng.normal(1.5, 0.5, size=n)
            q4_q38_l = rng.normal(1.2, 0.5, size=n)
            q38_orig_l = rng.normal(-1.4, 0.5, size=n)
            q38_q38_l = rng.normal(1.6, 0.5, size=n)
            q38_q4_l = rng.normal(1.3, 0.5, size=n)
            sig = lambda x: 1.0 / (1.0 + np.exp(-x))
            npz_path = out / 'modernbert_oof_predictions.npz'
            np.savez(
                npz_path,
                item_ids=item_ids,
                folds=folds,
                doc_ids=doc_ids,
                trained_on_qwen4_orig_logits=q4_orig_l,
                trained_on_qwen4_qwen4_logits=q4_q4_l,
                trained_on_qwen4_qwen38_logits=q4_q38_l,
                trained_on_qwen4_orig_probs=sig(q4_orig_l),
                trained_on_qwen4_qwen4_probs=sig(q4_q4_l),
                trained_on_qwen4_qwen38_probs=sig(q4_q38_l),
                trained_on_qwen38_orig_logits=q38_orig_l,
                trained_on_qwen38_qwen38_logits=q38_q38_l,
                trained_on_qwen38_qwen4_logits=q38_q4_l,
                trained_on_qwen38_orig_probs=sig(q38_orig_l),
                trained_on_qwen38_qwen38_probs=sig(q38_q38_l),
                trained_on_qwen38_qwen4_probs=sig(q38_q4_l),
            )
            (out / 'fit_summary.json').write_text(json.dumps({
                'row': 'MV-109',
                'gate': mod.GATE,
                'freeze_sha256': frz_sha,
                'oof_predictions_sha256': mod.mtm._sha256_file(npz_path),
                'zero_doc_leakage_verified': True,
                'mv84_fold_doc_match_verified': True,
            }), encoding='utf-8')
            (out / 'latency.json').write_text(json.dumps({
                'row': 'MV-109',
                'gate': mod.GATE,
                'freeze_sha256': frz_sha,
                'checkpoint_fold': 0,
                'median_ms': 14.2,
                'p95_ms': 22.8,
                'mean_ms': 15.1,
                'peak_vram_mb': 1520.0,
                'share_under_100ms': 1.0,
                'n_sentences': n,
            }), encoding='utf-8')

            res = mod.evaluate(
                out=out, mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'],
                model_dir=fx['model_dir'], record_path=rec, expected_sha256=None,
                bootstrap_draws=40,
            )
            self.assertEqual(res['n_both_valid'], n)
            self.assertTrue(res['parity_checks']['ok'])
            self.assertLessEqual(res['parity_checks']['max_abs_diff'], mod.PARITY_ATOL)
            self.assertEqual(set(res['pooled_cross_generator']['arms'].keys()), set(mod.EVAL_ARMS))
            self.assertEqual(set(res['pooled_same_generator']['arms'].keys()), set(mod.SAME_GEN_ARMS))
            self.assertEqual(res['verdicts']['trained_latency_viability_verdict'], 'under_100ms_per_sentence')
            self.assertIn(res['verdicts']['g06_rescue_bar_verdict'], (
                'rescues_g06_bar_cross_model', 'beats_mv106_below_g06_bar', 'no_gain_over_mv106',
            ))

            # Topic-confound check: exact corpus-sentence topic_cosine correlation matches manual computation
            mb_arm = res['cross_qwen4_to_qwen38']['arms']['mv109_modernbert_large_oof']
            expected_r = mv106._weighted_pearson_abs(sig(q4_orig_l), fx['topic_cos'], np.ones(n))
            self.assertAlmostEqual(mb_arm['abs_pearson_r_with_topic_cosine']['figure'], expected_r, places=12)

            # Parity guard: perturbing mv106/results.json must fail closed
            mv106_res_path = fx['mv106_dir'] / 'results.json'
            mv106_res = json.loads(mv106_res_path.read_text(encoding='utf-8'))
            mv106_res['pooled_cross_generator']['arms']['bge_doc_centred_logreg_oof']['roc_auc']['figure'] += 1e-6
            mv106_res_path.write_text(json.dumps(mv106_res), encoding='utf-8')
            # Re-freeze hashes to isolate parity failure from hash failure
            (out / 'results.json').unlink()
            out2 = root / 'mv109-out2'
            rec2 = root / 'prereg2.json'
            mod.freeze(
                mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'], model_dir=fx['model_dir'],
                out=out2, record_path=rec2, expected_sha256=None,
            )
            frz2 = mod.verify_freeze(
                out=out2, mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'],
                model_dir=fx['model_dir'], record_path=rec2, expected_sha256=None,
            )['freeze_sha256']
            for fname in (
                'modernbert_oof_predictions.npz', 'judge_qwen4_on_qwen38.jsonl',
                'judge_qwen38_on_qwen4.jsonl',
            ):
                (out2 / fname).write_bytes((out / fname).read_bytes())
            for jname in ('fit_summary.json', 'latency.json', 'judge_summary_qwen4_on_qwen38.json', 'judge_summary_qwen38_on_qwen4.json'):
                obj = json.loads((out / jname).read_text(encoding='utf-8'))
                obj['freeze_sha256'] = frz2
                (out2 / jname).write_text(json.dumps(obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.evaluate(
                    out=out2, mv84_dir=fx['mv84_dir'], mv106_dir=fx['mv106_dir'],
                    model_dir=fx['model_dir'], record_path=rec2, expected_sha256=None,
                    bootstrap_draws=20,
                )

    def test_evaluate_verdicts_all_four_axes_and_fail_closed_safety(self):
        # 1. Rescues G-06 bar cross-model + fast clears + content controlled + under 100ms
        pc, lat = _make_verdict_inputs(
            arm_rocs={'mv109_modernbert_large_oof': (0.85, 0.80), 'mv109_llm_cross_model_judge': (0.82, 0.77)},
            arm_r_topics={'mv109_modernbert_large_oof': 0.12},
            deltas_vs_mv106={'mv109_modernbert_large_oof': (0.23, 0.18)},
            delta_slow_minus_fast=(-0.03, -0.07),
            latency={'median_ms': 15.0, 'p95_ms': 25.0},
        )
        v = mod.evaluate_verdicts(pc, lat)
        self.assertEqual(v['g06_rescue_bar_verdict'], 'rescues_g06_bar_cross_model')
        self.assertEqual(v['g06_fast_vs_slow_verdict'], 'fast_modernbert_clears_or_matches_slow')
        self.assertEqual(v['g06_topic_confound_verdict'], 'content_controlled_register_signal')
        self.assertEqual(v['trained_latency_viability_verdict'], 'under_100ms_per_sentence')

        # 2. High topic confound (> 0.25) blocks rescue bar and topic_confound verdict, but beats MV-106
        pc2, lat2 = _make_verdict_inputs(
            arm_rocs={'mv109_modernbert_large_oof': (0.85, 0.80)},
            arm_r_topics={'mv109_modernbert_large_oof': 0.26},
            deltas_vs_mv106={'mv109_modernbert_large_oof': (0.20, 0.15)},
            delta_slow_minus_fast=(-0.10, -0.15),
            latency={'median_ms': 50.0, 'p95_ms': 100.0},
        )
        v2 = mod.evaluate_verdicts(pc2, lat2)
        self.assertEqual(v2['g06_rescue_bar_verdict'], 'beats_mv106_below_g06_bar')
        self.assertEqual(v2['g06_fast_vs_slow_verdict'], 'fast_modernbert_clears_or_matches_slow')
        self.assertEqual(v2['g06_topic_confound_verdict'], 'topic_confounded_or_null')
        self.assertEqual(v2['trained_latency_viability_verdict'], 'over_100ms_per_sentence')

        # 3. Slow LLM beats fast significantly
        pc3, lat3 = _make_verdict_inputs(
            arm_rocs={'mv109_modernbert_large_oof': (0.65, 0.60), 'mv109_llm_cross_model_judge': (0.76, 0.71)},
            deltas_vs_mv106={'mv109_llm_cross_model_judge': (0.14, 0.08)},
            delta_slow_minus_fast=(0.11, 0.05),
        )
        v3 = mod.evaluate_verdicts(pc3, lat3)
        self.assertEqual(v3['g06_rescue_bar_verdict'], 'beats_mv106_below_g06_bar')
        self.assertEqual(v3['g06_fast_vs_slow_verdict'], 'slow_llm_beats_fast_significantly')
        self.assertEqual(v3['g06_topic_confound_verdict'], 'content_controlled_register_signal')

        # 4. Both weak below bar & no gain over MV-106
        pc4, lat4 = _make_verdict_inputs(
            arm_rocs={'mv109_modernbert_large_oof': (0.60, 0.55), 'mv109_llm_cross_model_judge': (0.61, 0.56)},
            deltas_vs_mv106={},
            delta_slow_minus_fast=(0.01, -0.02),
        )
        v4 = mod.evaluate_verdicts(pc4, lat4)
        self.assertEqual(v4['g06_rescue_bar_verdict'], 'no_gain_over_mv106')
        self.assertEqual(v4['g06_fast_vs_slow_verdict'], 'both_weak_below_bar')
        self.assertEqual(v4['g06_topic_confound_verdict'], 'topic_confounded_or_null')

        # 5. Fail-closed on None / NaN / inf / -inf / bool / <= 0.0 latency
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            pc_bad, _ = _make_verdict_inputs(
                arm_rocs={'mv109_modernbert_large_oof': (bad, bad), 'mv109_llm_cross_model_judge': (bad, bad)},
                arm_r_topics={'mv109_modernbert_large_oof': bad},
                deltas_vs_mv106={'mv109_modernbert_large_oof': (bad, bad)},
                delta_slow_minus_fast=(bad, bad),
            )
            vb = mod.evaluate_verdicts(pc_bad, {'median_ms': bad, 'p95_ms': bad})
            self.assertEqual(vb['g06_rescue_bar_verdict'], 'no_gain_over_mv106')
            self.assertEqual(vb['g06_fast_vs_slow_verdict'], 'both_weak_below_bar')
            self.assertEqual(vb['g06_topic_confound_verdict'], 'topic_confounded_or_null')
            self.assertEqual(vb['trained_latency_viability_verdict'], 'over_100ms_per_sentence')

        vb_zero = mod.evaluate_verdicts(pc, {'median_ms': 0.0, 'p95_ms': 10.0})
        self.assertEqual(vb_zero['trained_latency_viability_verdict'], 'over_100ms_per_sentence')


if __name__ == '__main__':
    unittest.main()
