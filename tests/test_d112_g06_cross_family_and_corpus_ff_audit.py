"""Tests for MV-120 Step 1: D-112 G-06 Cross-Family Generalization & Full-Corpus Unperturbed FF Audit."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_g06_cross_family_and_corpus_ff_audit as mod
from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_g06_register_fit_rescue as mv109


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
    """Create unparseable raw-byte upstream files (including symlinks) to verify strict Step-1 blindness."""
    mv84 = root / 'mv84'
    mv92 = root / 'mv92'
    mv106_dir = root / 'mv106'
    mv109_dir = root / 'mv109'
    model_dir = root / 'modernbert_large'
    bge_dir = root / 'bge_m3'
    blobs_dir = root / 'hf_blobs'
    for d in (mv84, mv92, mv106_dir, mv109_dir, model_dir, bge_dir, blobs_dir):
        d.mkdir(parents=True, exist_ok=True)
    for fname in mod.MV84_PINNED_FILES:
        p = mv84 / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f'UNPARSEABLE_RAW_MV84_{fname}'.encode('utf-8'))
    for fname in mod.MV92_PINNED_FILES:
        (mv92 / fname).write_bytes(f'UNPARSEABLE_RAW_MV92_{fname}'.encode('utf-8'))
    for fname in mod.MV106_PINNED_FILES:
        (mv106_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV106_{fname}'.encode('utf-8'))
    for fname in mod.MV109_PINNED_FILES:
        (mv109_dir / fname).write_bytes(f'UNPARSEABLE_RAW_MV109_{fname}'.encode('utf-8'))
    # Use symlinks for HF model snapshots to verify os.path.realpath resolution
    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        target = blobs_dir / f'mb_{fname}'
        target.write_bytes(f'UNPARSEABLE_RAW_MB_{fname}'.encode('utf-8'))
        os.symlink(target, model_dir / fname)
    for fname in mod.BGE_M3_PINNED_FILES:
        target = blobs_dir / f'bge_{fname}'
        target.write_bytes(f'UNPARSEABLE_RAW_BGE_{fname}'.encode('utf-8'))
        os.symlink(target, bge_dir / fname)
    return {
        'mv84_dir': mv84,
        'mv92_dir': mv92,
        'mv106_dir': mv106_dir,
        'mv109_dir': mv109_dir,
        'model_dir': model_dir,
        'bge_dir': bge_dir,
    }


def _build_synthetic_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    pairs_per_doc: int = 4,
    extra_natural_per_doc: int = 6,
    dim: int = 16,
) -> dict:
    """Build a complete synthetic MV-84 + MV-92 + MV-106 + MV-109 + HF fixture for Step-2 tests."""
    rng = np.random.default_rng(120999)
    mv84 = root / 'mv84'
    mv92 = root / 'mv92'
    mv106_dir = root / 'mv106'
    mv109_dir = root / 'mv109'
    model_dir = root / 'modernbert_large'
    bge_dir = root / 'bge_m3'
    for d in (mv84, mv92, mv106_dir, mv109_dir, model_dir, bge_dir):
        d.mkdir(parents=True, exist_ok=True)

    doc_ids_all = [f'synth_doc_{d:02d}' for d in range(n_docs)]
    substantive = ROLES_9[:8]
    sents_per_doc = pairs_per_doc + extra_natural_per_doc
    n_natural = n_docs * sents_per_doc

    # MV-84 plan, sections_compat, table_compat, fold checkpoints
    plan = {'heads': {'role': {'classes': ROLES_9}, 'marks': {}}}
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    table_lines: list[str] = []
    sec_lines: list[str] = []
    natural_texts: list[str] = []
    natural_docs: list[str] = []
    natural_folds: list[int] = []

    style_dir = rng.normal(size=dim)
    style_dir /= np.linalg.norm(style_dir)
    doc_topics: dict[str, np.ndarray] = {}
    for doc_id in doc_ids_all:
        tv = rng.normal(size=dim)
        tv /= np.linalg.norm(tv)
        doc_topics[doc_id] = tv

    bge_all = np.zeros((n_natural, dim), dtype=np.float32)
    doc_mean_bge = np.zeros((n_docs, dim), dtype=np.float32)

    g_idx = 0
    for d_idx, doc_id in enumerate(doc_ids_all):
        fold = d_idx % 5
        sec_id = f'sec_{d_idx:02d}_0'
        frame_texts: list[str] = []
        tv = doc_topics[doc_id]
        doc_vecs_tmp: list[np.ndarray] = []
        for s_idx in range(sents_per_doc):
            txt = (
                f'Experimental measurements at station {g_idx + 1} recorded a 12.5 percent gain '
                f'in thermal conductivity under controlled cyclic pressure.'
            )
            frame_texts.append(txt)
            natural_texts.append(txt)
            natural_docs.append(doc_id)
            natural_folds.append(fold)
            table_lines.append(json.dumps({
                'doc': doc_id,
                'section': sec_id,
                'sentence': s_idx,
                'fold': fold,
            }))
            v = tv + rng.normal(scale=0.15, size=dim) - 0.35 * style_dir
            v_norm = (v / np.linalg.norm(v)).astype(np.float32)
            bge_all[g_idx] = v_norm
            doc_vecs_tmp.append(v_norm.astype(np.float64))
            g_idx += 1
        doc_mean_bge[d_idx] = np.mean(doc_vecs_tmp, axis=0).astype(np.float32)
        sec_lines.append(json.dumps({
            'doc': doc_id,
            'section': sec_id,
            'paragraphs': [{'frame': frame_texts}],
        }))

    (mv84 / 'table_compat.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    (mv84 / 'sections_compat.jsonl').write_text('\n'.join(sec_lines) + '\n', encoding='utf-8')
    plan_sha = mod.mtm._sha256_file(mv84 / 'plan.json')
    for f in range(5):
        fdir = mv84 / f'fold-{f}'
        fdir.mkdir(parents=True, exist_ok=True)
        ckpt_p = fdir / f'shared-s{mod.MV84_INIT_SEED}.safetensors'
        ckpt_p.write_bytes(f'SYNTH_CKPT_{f}'.encode('utf-8'))
        (fdir / f'shared-s{mod.MV84_INIT_SEED}.json').write_text(json.dumps({
            'fold': f,
            'arm': 'shared',
            'seed': mod.MV84_INIT_SEED,
            'plan_sha256': plan_sha,
            'weights_sha256': mod.mtm._sha256_file(ckpt_p),
        }), encoding='utf-8')

    # MV-92 vectors.npz
    np.savez(mv92 / 'vectors.npz', bge_m3_indep=bge_all)

    # HF dummy files
    for fname in mod.MODERNBERT_LARGE_PINNED_FILES:
        (model_dir / fname).write_bytes(f'SYNTH_MB_{fname}'.encode('utf-8'))
    for fname in mod.BGE_M3_PINNED_FILES:
        (bge_dir / fname).write_bytes(f'SYNTH_BGE_{fname}'.encode('utf-8'))

    # MV-106 pairs, rewrites, embeddings, results
    n_pairs_total = n_docs * pairs_per_doc
    items = []
    q4_rows = []
    q38_rows = []
    orig_vecs = np.zeros((n_pairs_total, dim), dtype=np.float32)
    q4_vecs = np.zeros((n_pairs_total, dim), dtype=np.float32)
    q38_vecs = np.zeros((n_pairs_total, dim), dtype=np.float32)
    q4_mask = np.ones(n_pairs_total, dtype=bool)
    q38_mask = np.ones(n_pairs_total, dtype=bool)
    orig_rg04 = np.zeros((n_pairs_total, 5), dtype=np.float32)
    q4_rg04 = np.zeros((n_pairs_total, 5), dtype=np.float32)
    q38_rg04 = np.zeros((n_pairs_total, 5), dtype=np.float32)

    p_idx = 0
    for d_idx, doc_id in enumerate(doc_ids_all):
        fold = d_idx % 5
        tv = doc_topics[doc_id]
        for s_idx in range(pairs_per_doc):
            eval_idx = d_idx * sents_per_doc + s_idx
            iid = f'mv106_{p_idx:04d}'
            role = substantive[p_idx % len(substantive)]
            orig_txt = natural_texts[eval_idx]
            q4_txt = (
                f'In general, this generic summary notes that station {eval_idx + 1} saw a 12.5 percent '
                f'improvement in thermal conductivity during cyclic pressure testing.'
            )
            q38_txt = (
                f'Overall, this plain default overview states that station {eval_idx + 1} achieved a '
                f'12.5 percent increase in thermal conductivity under cyclic pressure.'
            )
            items.append({
                'item_id': iid,
                'eval_idx': eval_idx,
                'doc_id': doc_id,
                'fold': fold,
                'section_id': f'sec_{d_idx:02d}_0',
                'sent_idx': s_idx,
                'mv84_role': role,
                'mv84_role_prob': 0.9,
                'word_count': len(orig_txt.split()),
                'original_text': orig_txt,
            })
            # Drop the very last item from qwen4 to test n_both_valid filtering
            is_valid_q4 = p_idx != (n_pairs_total - 1)
            q4_mask[p_idx] = is_valid_q4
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
            orig_vecs[p_idx] = bge_all[eval_idx]
            v_q4 = tv + rng.normal(scale=0.12, size=dim) + 0.40 * style_dir
            v_q38 = tv + rng.normal(scale=0.12, size=dim) + 0.35 * style_dir
            q4_vecs[p_idx] = (v_q4 / np.linalg.norm(v_q4)).astype(np.float32)
            q38_vecs[p_idx] = (v_q38 / np.linalg.norm(v_q38)).astype(np.float32)
            orig_rg04[p_idx] = np.asarray(mv106._rg04_vector(orig_txt), dtype=np.float32)
            q4_rg04[p_idx] = np.asarray(mv106._rg04_vector(q4_txt), dtype=np.float32)
            q38_rg04[p_idx] = np.asarray(mv106._rg04_vector(q38_txt), dtype=np.float32)
            p_idx += 1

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

    # MV-109 modernbert_oof_predictions.npz + results.json for parity lock
    n_both = len(sel_items)
    q4_orig_l = rng.normal(loc=-1.5, scale=0.4, size=n_both)
    q4_q4_l = rng.normal(loc=1.8, scale=0.4, size=n_both)
    q4_q38_l = rng.normal(loc=1.5, scale=0.4, size=n_both)
    q38_orig_l = rng.normal(loc=-1.4, scale=0.4, size=n_both)
    q38_q38_l = rng.normal(loc=1.7, scale=0.4, size=n_both)
    q38_q4_l = rng.normal(loc=1.4, scale=0.4, size=n_both)
    np.savez(
        mv109_dir / 'modernbert_oof_predictions.npz',
        item_ids=np.asarray([it['item_id'] for it in sel_items]),
        folds=folds,
        doc_ids=np.asarray(item_docs),
        trained_on_qwen4_orig_logits=q4_orig_l,
        trained_on_qwen4_qwen4_logits=q4_q4_l,
        trained_on_qwen4_qwen38_logits=q4_q38_l,
        trained_on_qwen4_orig_probs=g05._sigmoid(q4_orig_l),
        trained_on_qwen4_qwen4_probs=g05._sigmoid(q4_q4_l),
        trained_on_qwen4_qwen38_probs=g05._sigmoid(q4_q38_l),
        trained_on_qwen38_orig_logits=q38_orig_l,
        trained_on_qwen38_qwen38_logits=q38_q38_l,
        trained_on_qwen38_qwen4_logits=q38_q4_l,
        trained_on_qwen38_orig_probs=g05._sigmoid(q38_orig_l),
        trained_on_qwen38_qwen38_probs=g05._sigmoid(q38_q38_l),
        trained_on_qwen38_qwen4_probs=g05._sigmoid(q38_q4_l),
    )
    mb_arm = ('mv109_modernbert_large_oof',)
    _, r_c438 = mv109._evaluate_regime_arms(
        {'mv109_modernbert_large_oof': {'orig': g05._sigmoid(q4_orig_l), 'rew': g05._sigmoid(q4_q38_l)}},
        mb_arm, topic_cos, boot_w,
    )
    _, r_c384 = mv109._evaluate_regime_arms(
        {'mv109_modernbert_large_oof': {'orig': g05._sigmoid(q38_orig_l), 'rew': g05._sigmoid(q38_q4_l)}},
        mb_arm, topic_cos, boot_w,
    )
    _, r_sq4 = mv109._evaluate_regime_arms(
        {'mv109_modernbert_large_oof': {'orig': g05._sigmoid(q4_orig_l), 'rew': g05._sigmoid(q4_q4_l)}},
        mb_arm, topic_cos, boot_w,
    )
    _, r_sq38 = mv109._evaluate_regime_arms(
        {'mv109_modernbert_large_oof': {'orig': g05._sigmoid(q38_orig_l), 'rew': g05._sigmoid(q38_q38_l)}},
        mb_arm, topic_cos, boot_w,
    )
    mv109_pooled_cross = mv109._evaluate_pooled_arms(r_c438, r_c384, mb_arm, ())
    mv109_pooled_same = mv109._evaluate_pooled_arms(r_sq4, r_sq38, mb_arm, ())
    mv109_results = {
        'row': 'MV-109',
        'n_both_valid': n_both,
        'pooled_cross_generator': mv109_pooled_cross,
        'pooled_same_generator': mv109_pooled_same,
    }
    (mv109_dir / 'results.json').write_text(json.dumps(mv109_results), encoding='utf-8')

    return {
        'mv84_dir': mv84,
        'mv92_dir': mv92,
        'mv106_dir': mv106_dir,
        'mv109_dir': mv109_dir,
        'model_dir': model_dir,
        'bge_dir': bge_dir,
        'n_both_valid': n_both,
        'n_natural': n_natural,
        'bge_all': bge_all,
        'style_dir': style_dir,
        'doc_topics': doc_topics,
        'sel_items': sel_items,
    }


def _make_loopback_rewrite_server(*, fail_fraction: float = 0.0, tag: str = 'gemma'):
    """Start an offline loopback OpenAI-compatible server for rewrite generation tests."""
    call_count = {'n': 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            msgs = body.get('messages', [])
            user_msg = msgs[-1]['content'] if msgs else ''
            start = user_msg.find('<<<SENTENCE>>>\n')
            end = user_msg.find('\n<<</SENTENCE>>>')
            orig = user_msg[start + len('<<<SENTENCE>>>\n'):end].strip() if start >= 0 and end > start else ''
            call_count['n'] += 1

            # Keep 2-item smoke checks valid; optionally corrupt corpus items to test valid_rate floor
            if call_count['n'] > 2 and fail_fraction > 0.0 and (call_count['n'] % max(1, int(round(1.0 / fail_fraction))) == 0):
                rew = orig  # identical -> rejected by validator
            else:
                rew = f'In plain {tag} neutral prose, {orig[0].lower() + orig[1:]}'
            content = f'<think>rewriting sentence cleanly</think>\n{json.dumps({"rewritten_sentence": rew})}'
            resp = {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]}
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
    return server, f'http://127.0.0.1:{port}/v1'


def _box(fig, lo=None, hi=None):
    return {'figure': fig, 'ci_lo': lo, 'ci_hi': hi, 'n_boot': 2000}


class TestMV120CrossFamilyAndCorpusFFAudit(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = _write_dummy_upstream(root)
            out = root / 'mv120-out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    **up,
                    out=out,
                    record_path=rec,
                    expected_sha256=None,
                )
                ver = mod.verify_freeze(
                    out=out,
                    **up,
                    record_path=rec,
                    expected_sha256=None,
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertFalse(frz['model_weights_loaded'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            total_upstream = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_upstream, mod.TOTAL_PINNED_UPSTREAM_FILES)

            # Extra file refusal
            extra = out / 'extra.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)
            extra.unlink()

            # Upstream tamper refusal (through symlink target)
            orig_bytes = (up['bge_dir'] / 'config.json').read_bytes()
            Path(os.path.realpath(up['bge_dir'] / 'config.json')).write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)
            Path(os.path.realpath(up['bge_dir'] / 'config.json')).write_bytes(orig_bytes)

            # Preregistration tamper refusal
            rec_obj = json.loads(rec.read_text(encoding='utf-8'))
            rec_obj['bootstrap_draws'] = 999
            rec.write_text(json.dumps(rec_obj), encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(out=out, **up, record_path=rec, expected_sha256=None)

    def test_sp04_rewrite_validators_and_valid_rate_floor(self):
        orig = 'Our experiment recorded a 14.5 % gain across 12 trials at 25 degrees Celsius.'
        good = 'In our experiment, throughput rose by 14.5 % over 12 trials conducted at 25 degrees Celsius.'
        bad_num = 'In our experiment, throughput rose by 19.0 % over 12 trials conducted at 25 degrees Celsius.'
        short = '14.5 % 12 25.'

        self.assertTrue(mv106.validate_rewrite_content(orig, good)['valid'])
        self.assertIn('number_mismatch', mv106.validate_rewrite_content(orig, bad_num)['reasons'])
        self.assertIn('identical', mv106.validate_rewrite_content(orig, orig)['reasons'])
        self.assertIn('length_out_of_range', mv106.validate_rewrite_content(orig, short)['reasons'])

        # Test fail-closed valid_rate < 0.80 floor in generate()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=5, pairs_per_doc=3, extra_natural_per_doc=2)
            up = {k: fx[k] for k in ('mv84_dir', 'mv92_dir', 'mv106_dir', 'mv109_dir', 'model_dir', 'bge_dir')}
            out = root / 'mv120-out'
            rec = root / 'prereg.json'
            mod.freeze(**up, out=out, record_path=rec, expected_sha256=None)

            srv, url = _make_loopback_rewrite_server(fail_fraction=0.5, tag='gemma')
            try:
                with self.assertRaises(SystemExit) as cm:
                    mod.generate(
                        'gemma_26b',
                        out=out,
                        **up,
                        record_path=rec,
                        expected_sha256=None,
                        base_url=url,
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                self.assertIn('valid_rate', str(cm.exception))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_zero_doc_leakage_lofo_splits_and_oof_calibration(self):
        folds = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
        docs = [f'd{i}' for i in range(10)]
        orig = [f'orig_{i}' for i in range(10)]
        rew_map = {
            'qwen4_35b': [f'q4_{i}' for i in range(10)],
            'qwen38_27b': [f'q38_{i}' for i in range(10)],
            'gemma_26b': [f'gm_{i}' for i in range(10)],
            'granite_30b': [f'gr_{i}' for i in range(10)],
        }
        valid_masks = {k: np.ones(10, dtype=bool) for k in rew_map}
        valid_masks['gemma_26b'][0] = False  # invalid rewrite should be skipped

        for regime in mod.FIT_REGIMES:
            for k in range(5):
                tr_examples, tr_docs, va_docs = mod.build_regime_fold_training_examples(
                    regime,
                    fold=k,
                    folds=folds,
                    item_docs=docs,
                    orig_texts=orig,
                    rew_texts_by_gen=rew_map,
                    valid_masks_by_gen=valid_masks,
                )
                self.assertTrue(set(tr_docs).isdisjoint(set(va_docs)))
                n_pos = sum(1 for _, y in tr_examples if y == 1.0)
                n_neg = sum(1 for _, y in tr_examples if y == 0.0)
                self.assertEqual(n_pos, n_neg)
                # Ensure no text from validation fold k appears in tr_examples
                va_indices = set(np.where(folds == k)[0].tolist())
                for txt, _ in tr_examples:
                    idx = int(txt.split('_')[-1])
                    self.assertNotIn(idx, va_indices)

        # Test OOF threshold calibration: tau_k depends ONLY on fold != k
        rng = np.random.default_rng(120777)
        nat_folds = np.repeat(np.arange(5, dtype=np.int64), 20)
        nat_docs = [f'doc_{i // 10:02d}' for i in range(100)]
        nat_probs = rng.uniform(0.0, 1.0, size=100)
        taus_a = mod.calibrate_oof_ff_thresholds(nat_probs, nat_folds, nat_docs, target_ff_per_doc=3.0)

        # Perturb fold 0 natural scores drastically -> tau_0 MUST be bit-identical
        nat_probs_b = nat_probs.copy()
        nat_probs_b[nat_folds == 0] = 0.9999
        taus_b = mod.calibrate_oof_ff_thresholds(nat_probs_b, nat_folds, nat_docs, target_ff_per_doc=3.0)
        self.assertEqual(taus_a[0], taus_b[0])
        # Verify empirical training FF/doc <= target on fold 0's training split
        tr_mask = nat_folds != 0
        tr_n_docs = len(set(d for d, m in zip(nat_docs, tr_mask) if m))
        emp_tr_ff = float(np.sum(nat_probs[tr_mask] >= taus_a[0])) / float(tr_n_docs)
        self.assertLessEqual(emp_tr_ff, 3.0 + 1e-12)

    def test_end_to_end_synthetic_pipeline_and_npz_metadata_cross_check(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_synthetic_fixture(root, n_docs=10, pairs_per_doc=4, extra_natural_per_doc=6, dim=16)
            up = {k: fx[k] for k in ('mv84_dir', 'mv92_dir', 'mv106_dir', 'mv109_dir', 'model_dir', 'bge_dir')}
            out = root / 'mv120-out'
            rec = root / 'prereg.json'

            mod.freeze(**up, out=out, record_path=rec, expected_sha256=None)

            # 1. Generate gemma_26b & granite_30b via loopback servers
            for arm, tag in (('gemma_26b', 'gemma'), ('granite_30b', 'granite')):
                srv, url = _make_loopback_rewrite_server(fail_fraction=0.0, tag=tag)
                try:
                    gs = mod.generate(
                        arm,
                        out=out,
                        **up,
                        record_path=rec,
                        expected_sha256=None,
                        base_url=url,
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertEqual(gs['valid_rate'], 1.0)
                finally:
                    srv.shutdown()
                    srv.server_close()

            # 2. Embed rewrites with synthetic encoder matching mv92 parity
            bge_all = fx['bge_all']
            style_dir = fx['style_dir']
            orig_lookup = {it['original_text']: bge_all[it['eval_idx']] for it in fx['sel_items']}
            doc_topics = fx['doc_topics']

            def _stub_encoder(texts: list[str], _bge_dir: Path, _device: str, _bs: int) -> np.ndarray:
                rng = np.random.default_rng(120555)
                rows = []
                for t in texts:
                    if t in orig_lookup:
                        rows.append(orig_lookup[t])
                    else:
                        tv = doc_topics['synth_doc_00']
                        v = tv + rng.normal(scale=0.1, size=len(style_dir)) + 0.45 * style_dir
                        rows.append((v / np.linalg.norm(v)).astype(np.float32))
                return np.asarray(rows, dtype=np.float32)

            es = mod.embed_rewrites(
                out=out,
                **up,
                record_path=rec,
                expected_sha256=None,
                device='cpu',
                encoder_fn=_stub_encoder,
            )
            self.assertTrue(es['parity_ok'])
            self.assertEqual(es['n_gemma_26b_valid'], fx['n_both_valid'])
            self.assertEqual(es['n_granite_30b_valid'], fx['n_both_valid'])

            # 3. Fit with tiny deterministic synthetic trainer stub
            def _stub_fold_trainer(
                regime: str,
                fold: int,
                train_examples: list[tuple[str, float]],
                val_text_groups: dict[str, list[str]],
                natural_val_texts: list[str],
                _model_dir: Path,
                _ckpt_path: Path,
                _seed: int,
                _epochs: int,
                _batch_size: int,
            ) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
                def _score_list(txts: list[str]) -> np.ndarray:
                    out_l = []
                    for idx_t, t in enumerate(txts):
                        low = t.lower()
                        jitter = ((idx_t % 5) - 2) * 0.03
                        if 'plain gemma' in low or 'plain granite' in low or 'generic summary' in low or 'plain default' in low:
                            out_l.append(2.2 + jitter)
                        else:
                            out_l.append(-2.0 + jitter)
                    return np.asarray(out_l, dtype=np.float64)

                preds = {k: _score_list(v) for k, v in val_text_groups.items()}
                nat_p = _score_list(natural_val_texts)
                meta = {
                    'mv84_encoder_keys_loaded': 170,
                    'mv84_ignored_head_keys': 20,
                    'epoch_losses': [0.5, 0.2],
                    'wall_seconds': 0.01,
                }
                return preds, nat_p, meta

            fs = mod.fit(
                out=out,
                **up,
                record_path=rec,
                expected_sha256=None,
                epochs=2,
                batch_size=8,
                fold_trainer_fn=_stub_fold_trainer,
            )
            self.assertEqual(fs['n_pairs'], fx['n_both_valid'])
            self.assertEqual(fs['n_natural_sentences'], fx['n_natural'])

            # 4. Evaluate end-to-end
            res = mod.evaluate(
                out=out,
                **up,
                record_path=rec,
                expected_sha256=None,
                bootstrap_draws=25,
            )
            self.assertTrue(res['parity_checks']['mv106']['ok'])
            self.assertTrue(res['parity_checks']['mv109']['ok'])
            self.assertLessEqual(res['parity_checks']['mv106']['max_abs_diff'], 1e-12)
            self.assertLessEqual(res['parity_checks']['mv109']['max_abs_diff'], 1e-12)
            self.assertEqual(res['n_natural_sentences'], fx['n_natural'])
            self.assertEqual(
                res['verdicts']['g06_cross_family_transfer_verdict'],
                'qwen_transfers_cross_family',
            )
            self.assertEqual(
                res['verdicts']['g06_unperturbed_ff_volume_verdict'],
                'actionable_corpus_ff_volume',
            )

            # 5. NPZ metadata tamper refusal (corrupt fold_ids)
            npz_path = out / 'cross_family_oof_predictions.npz'
            with np.load(npz_path, allow_pickle=False) as old_npz:
                data = {k: old_npz[k] for k in old_npz.files}
            data['fold_ids'] = (data['fold_ids'] + 1) % 5
            np.savez(npz_path, **data)
            # Update fit_summary sha so we test specifically metadata cross-check, not sha mismatch
            fit_sum = json.loads((out / 'fit_summary.json').read_text(encoding='utf-8'))
            fit_sum['oof_predictions_sha256'] = mod.mtm._sha256_file(npz_path)
            (out / 'fit_summary.json').write_text(json.dumps(fit_sum), encoding='utf-8')
            with self.assertRaises(SystemExit) as cm:
                mod.evaluate(out=out, **up, record_path=rec, expected_sha256=None, bootstrap_draws=10)
            self.assertIn('fold_ids', str(cm.exception))

    def test_evaluate_verdicts_all_four_axes_and_fail_closed(self):
        def _make_arm(roc, lo, rt, ff050=2.0, ff080=0.5, rec080=0.60, rec5ff=0.70):
            return {
                'roc_auc': _box(roc, lo, 0.99),
                'abs_pearson_r_with_topic_cosine': _box(rt, 0.01, 0.20),
                'unperturbed_ff_per_doc_at_p050': ff050,
                'unperturbed_ff_per_doc_at_p080': ff080,
                'recall_at_p080': _box(rec080, 0.50, 0.70),
                'recall_at_5ff_per_doc': _box(rec5ff, 0.60, 0.80),
            }

        # Case 1: Strong cross-family transfer + LOFO beats qwen_only + actionable FF + content controlled
        pooled = {
            'arms': {
                'modernbert_qwen_only': _make_arm(0.78, 0.72, 0.12, ff050=3.0, rec5ff=0.65),
                'modernbert_lofo_multifamily': _make_arm(0.84, 0.79, 0.10, ff050=2.5, rec5ff=0.75),
                'bge_doc_centred_qwen_only': _make_arm(0.62, 0.55, 0.08),
                'bge_doc_centred_lofo': _make_arm(0.64, 0.58, 0.08),
            },
            'paired_diffs': {
                'modernbert_lofo_multifamily_minus_modernbert_qwen_only': {
                    'delta_roc_auc': _box(0.06, 0.02, 0.10),
                },
            },
        }
        gemma = {'arms': {'modernbert_qwen_only': _make_arm(0.76, 0.70, 0.11)}}
        granite = {'arms': {'modernbert_qwen_only': _make_arm(0.80, 0.74, 0.13)}}
        v1 = mod.evaluate_verdicts(pooled, gemma, granite)
        self.assertEqual(v1['g06_cross_family_transfer_verdict'], 'qwen_transfers_cross_family')
        self.assertEqual(v1['g06_lofo_multifamily_gain_verdict'], 'lofo_beats_qwen_only')
        self.assertEqual(v1['g06_unperturbed_ff_volume_verdict'], 'actionable_corpus_ff_volume')
        self.assertEqual(v1['g06_topic_confound_cross_family_verdict'], 'content_controlled_cross_family')

        # Case 2: Partial transfer (granite < 0.70), LOFO trails, high-conf actionable FF only
        pooled2 = {
            'arms': {
                'modernbert_qwen_only': _make_arm(0.71, 0.64, 0.15, ff050=12.0, ff080=3.5, rec080=0.45, rec5ff=0.35),
                'modernbert_lofo_multifamily': _make_arm(0.69, 0.62, 0.15, ff050=15.0, ff080=6.0, rec080=0.30, rec5ff=0.30),
                'bge_doc_centred_qwen_only': _make_arm(0.60, 0.52, 0.08),
                'bge_doc_centred_lofo': _make_arm(0.61, 0.53, 0.08),
            },
            'paired_diffs': {
                'modernbert_lofo_multifamily_minus_modernbert_qwen_only': {
                    'delta_roc_auc': _box(-0.02, -0.05, 0.01),
                },
            },
        }
        granite2 = {'arms': {'modernbert_qwen_only': _make_arm(0.66, 0.59, 0.15)}}
        v2 = mod.evaluate_verdicts(pooled2, gemma, granite2)
        self.assertEqual(v2['g06_cross_family_transfer_verdict'], 'partial_cross_family_transfer')
        self.assertEqual(v2['g06_lofo_multifamily_gain_verdict'], 'lofo_matches_or_trails_qwen_only')
        self.assertEqual(v2['g06_unperturbed_ff_volume_verdict'], 'high_conf_actionable_ff_volume')
        self.assertEqual(v2['g06_topic_confound_cross_family_verdict'], 'content_controlled_cross_family')

        # Case 3: Fail-closed on None, NaN, inf, -inf, and bool
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            pooled_bad = {
                'arms': {
                    'modernbert_qwen_only': _make_arm(bad, bad, bad, ff050=bad, ff080=bad, rec080=bad, rec5ff=bad),
                    'modernbert_lofo_multifamily': _make_arm(bad, bad, bad, ff050=bad, ff080=bad, rec080=bad, rec5ff=bad),
                    'bge_doc_centred_qwen_only': _make_arm(bad, bad, bad),
                    'bge_doc_centred_lofo': _make_arm(bad, bad, bad),
                },
                'paired_diffs': {
                    'modernbert_lofo_multifamily_minus_modernbert_qwen_only': {
                        'delta_roc_auc': _box(bad, bad, bad),
                    },
                },
            }
            vb = mod.evaluate_verdicts(pooled_bad, gemma, granite)
            self.assertEqual(vb['g06_cross_family_transfer_verdict'], 'qwen_family_overfit_or_null')
            self.assertEqual(vb['g06_lofo_multifamily_gain_verdict'], 'lofo_matches_or_trails_qwen_only')
            self.assertEqual(vb['g06_unperturbed_ff_volume_verdict'], 'corpus_ff_volume_too_high')
            self.assertEqual(vb['g06_topic_confound_cross_family_verdict'], 'topic_confounded_or_weak')

    def test_d089_unload_command_card_agnostic(self):
        for arm in mod.MODEL_ARMS:
            cmd = mod.build_d089_unload_command(arm)
            self.assertIn('/work/gpuqueue/bin/gq run -c llm=', cmd)
            if arm == 'granite_30b':
                self.assertIn(r'granite-4\.1-30b', cmd)
            proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == '__main__':
    unittest.main()
