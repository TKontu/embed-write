"""Tests for MV-106 Step 1: D-112 G-06 Content-Controlled Register-Fit Discovery."""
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

from experiments import d112_g06_register_fit_discovery as mod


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
    """Create minimal synthetic upstream files for Step-1 raw-byte freeze testing (unparseable JSON/NPZ!)."""
    mv84 = root / 'mv84'
    mv92 = root / 'mv92'
    units_dir = root / 'units'
    bge_dir = root / 'bge_m3'
    for d in (mv84, mv92, units_dir, bge_dir):
        d.mkdir(parents=True, exist_ok=True)
    for fname in mod.MV84_PINNED_FILES:
        (mv84 / fname).write_bytes(f'UNPARSEABLE_RAW_BYTES_MV84_{fname}'.encode('utf-8'))
    for fname in mod.MV92_PINNED_FILES:
        (mv92 / fname).write_bytes(f'UNPARSEABLE_RAW_BYTES_MV92_{fname}'.encode('utf-8'))
    units_path = units_dir / 'units-sentence.jsonl'
    units_path.write_bytes(b'UNPARSEABLE_RAW_BYTES_UNITS')
    for fname in mod.BGE_M3_PINNED_FILES:
        (bge_dir / fname).write_bytes(f'UNPARSEABLE_RAW_BYTES_BGE_{fname}'.encode('utf-8'))
    return {
        'mv84_dir': mv84,
        'mv92_dir': mv92,
        'units_path': units_path,
        'bge_dir': bge_dir,
    }


def _build_synthetic_corpus(root: Path, *, n_docs: int = 10, sents_per_doc: int = 16, dim: int = 16) -> dict:
    """Build a complete synthetic MV-84 + MV-92 + v3_units + BGE-M3 fixture for Step-2 pipeline tests."""
    rng = np.random.default_rng(106999)
    mv84 = root / 'mv84'
    mv92 = root / 'mv92'
    units_dir = root / 'units'
    bge_dir = root / 'bge_m3'
    for d in (mv84, mv92, units_dir, bge_dir):
        d.mkdir(parents=True, exist_ok=True)

    plan = {
        'heads': {
            'role': {'classes': ROLES_9},
            'marks': {},
        },
    }
    (mv84 / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    (mv84 / 'freeze.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
    (mv84 / 'config.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
    (mv84 / 'predictions.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
    (mv92 / 'freeze.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
    (mv92 / 'results.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
    for fname in mod.BGE_M3_PINNED_FILES:
        (bge_dir / fname).write_bytes(f'SYNTH_BGE_{fname}'.encode('utf-8'))

    substantive = ROLES_9[:8]
    table_lines: list[str] = []
    sec_lines: list[str] = []
    unit_lines: list[str] = []
    role_probs_list: list[np.ndarray] = []
    orig_vecs_list: list[np.ndarray] = []
    doc_topics: dict[str, np.ndarray] = {}

    for d_idx in range(n_docs):
        doc_id = f'synth_doc_{d_idx:02d}'
        fold = d_idx % 5
        topic_v = rng.normal(size=dim)
        topic_v /= np.linalg.norm(topic_v)
        doc_topics[doc_id] = topic_v

        sec_id = f'sec_{d_idx:02d}_0'
        frame_sents: list[str] = []
        for s_idx in range(sents_per_doc):
            if s_idx == sents_per_doc - 1:
                # Ineligible: outside role
                role_idx = 8
                text = (
                    f'This synthetic appendix sentence {s_idx} in document {d_idx} '
                    f'has enough words to pass length but is outside substantive roles.'
                )
            elif s_idx == sents_per_doc - 2:
                # Ineligible: too short
                role_idx = s_idx % 8
                text = 'Too short sentence.'
            elif s_idx == sents_per_doc - 3:
                # Ineligible: contains URL
                role_idx = s_idx % 8
                text = (
                    f'Data for trial {s_idx} can be downloaded at https://example.org/data '
                    f'with complete metadata and checksums for replication.'
                )
            else:
                role_idx = s_idx % 8
                val = 10 + d_idx + s_idx
                text = (
                    f'In study {d_idx}, the calibrated apparatus measured a response of {val} % '
                    f'across {3 + (s_idx % 4)} replicates under controlled laboratory conditions, '
                    f'which may indicate a modest effect.'
                )
            frame_sents.append(text)
            table_lines.append(json.dumps({
                'doc': doc_id,
                'section': sec_id,
                'sentence': s_idx,
                'fold': fold,
            }))
            unit_lines.append(json.dumps({
                'doc': doc_id,
                'text': text,
            }))
            probs = np.full(9, 0.02, dtype=np.float64)
            probs[role_idx] = 0.84
            role_probs_list.append(probs)

            # Corpus original vector: topic + negative style direction + noise
            style_dir = np.zeros(dim, dtype=np.float64)
            style_dir[0] = 1.0
            v = 0.75 * topic_v - 0.55 * style_dir + 0.12 * rng.normal(size=dim)
            v /= np.linalg.norm(v)
            orig_vecs_list.append(v.astype(np.float32))

        sec_lines.append(json.dumps({
            'doc': doc_id,
            'section': sec_id,
            'paragraphs': [{'frame': frame_sents}],
        }))

    (mv84 / 'table_compat.jsonl').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    (mv84 / 'sections_compat.jsonl').write_text('\n'.join(sec_lines) + '\n', encoding='utf-8')
    units_path = units_dir / 'units-sentence.jsonl'
    units_path.write_text('\n'.join(unit_lines) + '\n', encoding='utf-8')

    p_role = np.stack([np.asarray(role_probs_list, dtype=np.float32)] * 3, axis=0)
    np.savez(mv84 / 'predictions.npz', shared__role=p_role)

    bge_mat = np.asarray(orig_vecs_list, dtype=np.float32)
    np.savez(mv92 / 'vectors.npz', bge_m3_indep=bge_mat)

    return {
        'mv84_dir': mv84,
        'mv92_dir': mv92,
        'units_path': units_path,
        'bge_dir': bge_dir,
        'doc_topics': doc_topics,
        'bge_mat': bge_mat,
        'dim': dim,
    }


def _make_synthetic_encoder(bge_mat: np.ndarray, text_to_eval_idx: dict[str, int], doc_topics: dict[str, np.ndarray],
                            text_to_doc: dict[str, str], dim: int):
    """Deterministic synthetic encoder: exact match on originals, strong style shift on rewrites."""
    style_dir = np.zeros(dim, dtype=np.float64)
    style_dir[0] = 1.0

    def _encode(texts: list[str], bge_dir: Path, device: str, batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            if txt in text_to_eval_idx:
                out[i] = bge_mat[text_to_eval_idx[txt]]
            else:
                # Rewritten sentence: same doc topic, positive style shift (+0.65 * style_dir)
                # Slightly different secondary component per generator tag to test cross-generator transfer
                doc_id = text_to_doc.get(txt, sorted(doc_topics)[0])
                topic_v = doc_topics[doc_id]
                gen_shift = np.zeros(dim, dtype=np.float64)
                if 'plainly' in txt.lower():
                    gen_shift[1] = 0.15
                else:
                    gen_shift[2] = 0.15
                seed = abs(hash(txt)) % (2**31 - 1)
                noise = np.random.default_rng(seed).normal(scale=0.08, size=dim)
                v = 0.75 * topic_v + 0.65 * style_dir + gen_shift + noise
                v /= np.linalg.norm(v)
                out[i] = v.astype(np.float32)
        return out

    return _encode


class _LoopbackRewriteHandler(BaseHTTPRequestHandler):
    """Mock OpenAI-compatible gateway returning <think>-wrapped JSON rewrites."""

    mode = 'ok'
    call_count = 0

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(length).decode('utf-8'))
        _LoopbackRewriteHandler.call_count += 1
        user_msg = body['messages'][-1]['content']
        # Extract sentence between <<<SENTENCE>>> and <<</SENTENCE>>>
        start = user_msg.find('<<<SENTENCE>>>')
        end = user_msg.find('<<</SENTENCE>>>')
        orig = user_msg[start + len('<<<SENTENCE>>>'):end].strip() if start != -1 and end != -1 else user_msg

        if _LoopbackRewriteHandler.mode == 'identical':
            rewritten = orig
        elif _LoopbackRewriteHandler.mode == 'bad_number':
            rewritten = orig.replace('%', '% and 999 km')
        elif _LoopbackRewriteHandler.mode == 'qwen38':
            rewritten = 'Clearly stated, ' + orig.replace('may indicate', 'shows').replace(
                'calibrated apparatus measured', 'instrument recorded'
            )
        else:
            rewritten = 'Plainly put, ' + orig.replace('may indicate', 'points to').replace(
                'calibrated apparatus measured', 'device recorded'
            )

        content = f'<think>Rewriting style while keeping facts and numbers intact.</think>\n{json.dumps({"rewritten_sentence": rewritten})}'
        payload = {
            'choices': [{
                'message': {'content': content},
                'finish_reason': 'stop',
            }],
        }
        raw = json.dumps(payload).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestD112G06RegisterFitDiscovery(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self) -> None:
        """Step-1 freeze and verify-freeze hash raw bytes ONLY (zero np.load, zero JSON parse of upstream, zero model load)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            up = _write_dummy_upstream(root)
            out = root / 'mv106-out'
            rec = root / 'prereg.json'

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mod.freeze(
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    units_path=up['units_path'],
                    bge_dir=up['bge_dir'],
                    out=out,
                    record_path=rec,
                    expected_sha256=None,
                )
                self.assertFalse(frz['step2_run'])
                self.assertFalse(frz['upstream_json_parsed'])
                self.assertFalse(frz['np_load_called'])
                self.assertFalse(frz['model_weights_loaded'])
                self.assertEqual(frz['gpu_fits_run'], 0)
                self.assertEqual(frz['requests_sent'], 0)
                self.assertEqual(frz['cloud_spend_usd'], 0.0)
                self.assertEqual(sorted(p.name for p in out.iterdir()), ['freeze.json'])

                ver = mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    units_path=up['units_path'],
                    bge_dir=up['bge_dir'],
                    record_path=rec,
                    expected_sha256=None,
                )
                self.assertTrue(ver['ok'])
                self.assertEqual(ver['files'], ['freeze.json'])

            # Extra file in out dir -> refuse
            (out / 'extra.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    units_path=up['units_path'],
                    bge_dir=up['bge_dir'],
                    record_path=rec,
                    expected_sha256=None,
                )
            (out / 'extra.json').unlink()

            # Tamper upstream file -> refuse
            (up['mv92_dir'] / 'vectors.npz').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mod.verify_freeze(
                    out=out,
                    mv84_dir=up['mv84_dir'],
                    mv92_dir=up['mv92_dir'],
                    units_path=up['units_path'],
                    bge_dir=up['bge_dir'],
                    record_path=rec,
                    expected_sha256=None,
                )

    def test_build_pairs_eligibility_and_deterministic_balanced_draw(self) -> None:
        """build-pairs filters ineligible sentences and produces deterministic balanced role-stratified pairs."""
        self.assertFalse(mod.is_eligible_sentence('Too short.', 'report_finding_or_observation'))
        self.assertFalse(mod.is_eligible_sentence(
            'This sentence has plenty of words to pass length but has outside role.', 'outside'
        ))
        self.assertFalse(mod.is_eligible_sentence(
            'This sentence has plenty of words to pass length but has other role.', 'other'
        ))
        self.assertFalse(mod.is_eligible_sentence(
            'See https://example.org/file for the complete experimental dataset and notes.', 'describe_method_or_procedure'
        ))
        self.assertFalse(mod.is_eligible_sentence(
            '1 2 3 4 5 6 7 8 9 10 11 12 13 14.', 'report_finding_or_observation'
        ))
        self.assertFalse(mod.is_eligible_sentence(
            'starts with lowercase and therefore fails the prose capitalization check cleanly.', 'describe_method_or_procedure'
        ))
        self.assertTrue(mod.is_eligible_sentence(
            'In this trial, the calibrated sensor measured a 12 % gain across four independent replicates.',
            'report_finding_or_observation',
        ))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_corpus(root, n_docs=10, sents_per_doc=16, dim=16)
            out1 = root / 'out1'
            out2 = root / 'out2'
            for out in (out1, out2):
                mod.freeze(
                    mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    out=out, record_path=None, expected_sha256=None,
                )
            m1 = mod.build_pairs(
                out=out1, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                record_path=None, expected_sha256=None,
                min_sampled=50, min_docs=8, max_per_doc=8, max_pairs=80,
            )
            m2 = mod.build_pairs(
                out=out2, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                record_path=None, expected_sha256=None,
                min_sampled=50, min_docs=8, max_per_doc=8, max_pairs=80,
            )
            self.assertEqual(m1['n_sampled'], 80)
            self.assertEqual(m1['n_docs_represented'], 10)
            self.assertEqual([it['item_id'] for it in m1['items']], [it['item_id'] for it in m2['items']])
            self.assertEqual(m1['query_order'], m2['query_order'])
            self.assertTrue(all(it['mv84_role'] not in mod.OUTSIDE_ROLE_NAMES for it in m1['items']))
            # Fail closed when below min_sampled
            with self.assertRaises(SystemExit):
                mod.build_pairs(
                    out=out1, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    min_sampled=500, min_docs=8, max_per_doc=8, max_pairs=80,
                )

    def test_rewrite_validation_sp04_loopback_resume_and_d089_unload(self) -> None:
        """Content preservation (SP-04 numbers, length ratio, non-identical), $GQ_MODEL guard, resume, D-089 unload."""
        orig = 'The cohort of 42 patients showed a 12.5 % reduction in symptoms over 6 months.'
        ok_rew = 'Across 6 months, symptoms fell by 12.5 % among the 42 patients in the group.'
        self.assertTrue(mod.validate_rewrite_content(orig, ok_rew)['valid'])
        self.assertIn('identical', mod.validate_rewrite_content(orig, orig.upper())['reasons'])
        self.assertIn('length_out_of_range', mod.validate_rewrite_content(orig, '42 patients, 12.5 %, 6 months.')['reasons'])
        self.assertIn('number_mismatch', mod.validate_rewrite_content(
            orig, 'Across 6 months, symptoms fell by 15.0 % among the 42 patients in the group.'
        )['reasons'])
        self.assertIn('number_mismatch', mod.validate_rewrite_content(
            orig, 'Across 6 months, symptoms fell by 12.5 % among the 42 patients and 99 controls in the group.'
        )['reasons'])

        # Prompt must never expose doc_id, section_id, or role name
        prompt = mod.format_rewrite_prompt({'item_id': 'x', 'original_text': orig})
        self.assertNotIn('synth_doc', prompt)
        self.assertNotIn('report_finding_or_observation', prompt)

        # D-089 unload helper
        unload_cmd = mod.build_d089_unload_command('qwen38_27b')
        self.assertIn(r'qwen3\.8-27b-hq', unload_cmd)
        self.assertIn('/api/models/unload/', unload_cmd)

        # Loopback server test: $GQ_MODEL guard + smoke + <think> strip + resume
        server = HTTPServer(('127.0.0.1', 0), _LoopbackRewriteHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fx = _build_synthetic_corpus(root, n_docs=5, sents_per_doc=12, dim=16)
                out = root / 'mv106-out'
                mod.freeze(
                    mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    out=out, record_path=None, expected_sha256=None,
                )
                mod.build_pairs(
                    out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    min_sampled=10, min_docs=5, max_per_doc=4, max_pairs=20,
                )

                # Non-loopback-override guard must refuse mismatched GQ_MODEL
                with mock.patch.dict(os.environ, {'GQ_LEASE': 'lease-1', 'GQ_MODEL': 'c0.wrong-model'}, clear=False):
                    with self.assertRaises(SystemExit):
                        mod.rewrite(
                            'qwen4_35b', out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                            units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                            record_path=None, expected_sha256=None,
                            base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=False,
                        )

                _LoopbackRewriteHandler.mode = 'ok'
                _LoopbackRewriteHandler.call_count = 0
                s1 = mod.rewrite(
                    'qwen4_35b', out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True,
                )
                self.assertTrue(s1['smoke_ok'])
                self.assertEqual(s1['n_total'], 20)
                self.assertEqual(s1['n_valid'], 20)
                self.assertEqual(s1['valid_rate'], 1.0)
                self.assertEqual(_LoopbackRewriteHandler.call_count, 22)  # 2 smoke + 20 items

                # Second run resumes cleanly with 0 new requests
                s2 = mod.rewrite(
                    'qwen4_35b', out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True,
                )
                self.assertEqual(s2['items_skipped_resume'], 20)
                self.assertEqual(s2['requests_sent'], 0)
                self.assertEqual(_LoopbackRewriteHandler.call_count, 22)
        finally:
            server.shutdown()
            server.server_close()

    def test_embed_parity_doc_centering_and_end_to_end_evaluate_with_oof_isolation(self) -> None:
        """End-to-end embed-rewrites + evaluate: parity check, doc-centering, 7 arms, cross-gen OOF, fold-perturbation, valid_rate refusal."""
        server = HTTPServer(('127.0.0.1', 0), _LoopbackRewriteHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fx = _build_synthetic_corpus(root, n_docs=10, sents_per_doc=16, dim=16)
                out = root / 'mv106-out'
                mod.freeze(
                    mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    out=out, record_path=None, expected_sha256=None,
                )
                manifest = mod.build_pairs(
                    out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    min_sampled=40, min_docs=10, max_per_doc=8, max_pairs=80,
                )

                _LoopbackRewriteHandler.mode = 'ok'
                mod.rewrite(
                    'qwen4_35b', out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True,
                )
                _LoopbackRewriteHandler.mode = 'qwen38'
                mod.rewrite(
                    'qwen38_27b', out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True,
                )

                # Build synthetic encoder mapping
                text_to_eval_idx = {it['original_text']: int(it['eval_idx']) for it in manifest['items']}
                text_to_doc: dict[str, str] = {}
                for arm in mod.MODEL_ARMS:
                    for line in (out / f'rewrites_{arm}.jsonl').read_text(encoding='utf-8').splitlines():
                        row = json.loads(line)
                        it = next(x for x in manifest['items'] if x['item_id'] == row['item_id'])
                        text_to_doc[row['rewritten_sentence']] = it['doc_id']

                enc_fn = _make_synthetic_encoder(fx['bge_mat'], text_to_eval_idx, fx['doc_topics'], text_to_doc, fx['dim'])

                # Parity refusal test with broken encoder
                def _bad_enc(texts: list[str], bge_dir: Path, device: str, batch_size: int = 32) -> np.ndarray:
                    rng = np.random.default_rng(1)
                    arr = rng.normal(size=(len(texts), fx['dim'])).astype(np.float32)
                    return arr / np.linalg.norm(arr, axis=1, keepdims=True)

                with self.assertRaises(SystemExit):
                    mod.embed_rewrites(
                        out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                        units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                        record_path=None, expected_sha256=None, encoder_fn=_bad_enc,
                    )

                emb_sum = mod.embed_rewrites(
                    out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None, encoder_fn=enc_fn,
                )
                self.assertTrue(emb_sum['parity_ok'])
                self.assertLessEqual(emb_sum['parity_max_abs_diff'], 1e-6)
                self.assertGreaterEqual(emb_sum['parity_min_cosine'], 0.99999)

                res = mod.evaluate(
                    out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                    units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                    record_path=None, expected_sha256=None, bootstrap_draws=100,
                )
                self.assertEqual(res['n_both_valid'], 80)
                self.assertEqual(set(res['pooled_cross_generator']['arms'].keys()), set(mod.EVAL_ARMS))
                self.assertGreater(res['pooled_cross_generator']['arms']['bge_doc_centred_logreg_oof']['roc_auc']['figure'], 0.95)
                self.assertGreater(res['pooled_cross_generator']['arms']['bge_doc_centred_logreg_oof']['within_pair_accuracy']['figure'], 0.90)
                self.assertIn('qwen4_35b', res['rg04_feature_report'])
                self.assertIn('qwen38_27b', res['rg04_feature_report'])
                self.assertIn('words', res['rg04_feature_report']['qwen4_35b'])
                self.assertEqual(res['verdicts']['g06_register_bar_verdict'], 'clears_g06_bar_cross_generator')
                self.assertEqual(res['verdicts']['g06_topic_confound_verdict'], 'style_survives_topic_removal')

                # OOF fold-perturbation isolation test: perturbing fold 0 test vectors MUST NOT change fold 1..4 OOF scores
                with np.load(out / 'rewrite_embeddings.npz', allow_pickle=False) as npz:
                    orig_vecs = np.asarray(npz['orig_vecs'], dtype=np.float64)
                    q4_vecs = np.asarray(npz['qwen4_vecs'], dtype=np.float64)
                    q38_vecs = np.asarray(npz['qwen38_vecs'], dtype=np.float64)
                    doc_means = np.asarray(npz['doc_mean_bge_vecs'], dtype=np.float64)
                    doc_ids = [str(x) for x in npz['doc_ids'].tolist()]
                    orig_rg04 = np.asarray(npz['orig_rg04'], dtype=np.float64)
                    q4_rg04 = np.asarray(npz['qwen4_rg04'], dtype=np.float64)
                    q38_rg04 = np.asarray(npz['qwen38_rg04'], dtype=np.float64)

                doc_to_mean = {d: doc_means[i] for i, d in enumerate(doc_ids)}
                folds = np.asarray([int(it['fold']) for it in manifest['items']], dtype=np.int64)
                roles = [str(it['mv84_role']) for it in manifest['items']]
                item_docs = [str(it['doc_id']) for it in manifest['items']]
                mu_per_item = np.asarray([doc_to_mean[d] for d in item_docs], dtype=np.float64)

                base_scores = mod._score_all_arms_oof(
                    orig_vecs, q4_vecs, q38_vecs, mu_per_item,
                    orig_rg04, q4_rg04, q38_rg04, roles, folds, item_docs,
                )
                # Perturb fold 0 vectors (both orig and rewrites) — must leave fold 0 predictions? No:
                # Perturbing fold 0 ONLY changes fold 0 test inputs, NOT fold 0 trained models!
                # Wait: perturbing fold 0 changes training data for folds 1..4, while fold 0's model
                # only trains on folds 1..4, so fold 0's predictions on UNPERTURBED fold 0 items must be
                # IDENTICAL when we instead perturb fold 1!
                q4_pert = q4_vecs.copy()
                q4_pert[folds == 0] = -q4_pert[folds == 0]
                pert_scores = mod._score_all_arms_oof(
                    orig_vecs, q4_pert, q38_vecs, mu_per_item,
                    orig_rg04, q4_rg04, q38_rg04, roles, folds, item_docs,
                )
                # Fold 0 models train ONLY on folds 1..4; so fold 0 orig scores (untouched) must be bit-identical!
                for arm in mod.EVAL_ARMS:
                    np.testing.assert_allclose(
                        base_scores['same_qwen4'][arm]['orig'][folds == 0],
                        pert_scores['same_qwen4'][arm]['orig'][folds == 0],
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        base_scores['cross_qwen4_to_qwen38'][arm]['rew'][folds == 0],
                        pert_scores['cross_qwen4_to_qwen38'][arm]['rew'][folds == 0],
                        atol=1e-12,
                    )

                # valid_rate < 0.85 fail-closed refusal
                sum_path = out / 'rewrite_summary_qwen4_35b.json'
                s_obj = json.loads(sum_path.read_text(encoding='utf-8'))
                s_obj['valid_rate'] = 0.80
                sum_path.write_text(json.dumps(s_obj), encoding='utf-8')
                with self.assertRaises(SystemExit):
                    mod.evaluate(
                        out=out, mv84_dir=fx['mv84_dir'], mv92_dir=fx['mv92_dir'],
                        units_path=fx['units_path'], bge_dir=fx['bge_dir'],
                        record_path=None, expected_sha256=None, bootstrap_draws=50,
                    )
        finally:
            server.shutdown()
            server.server_close()

    def test_evaluate_verdicts_all_branches_and_nan_none_bool_safety(self) -> None:
        """Exhaustive test of all 3 verdict axes plus fail-closed None/NaN/inf/bool handling."""
        def _blank_eval(roc_fig=0.55, roc_lo=0.50, wpa_fig=0.55, delta_lo=-0.05):
            arms = {
                a: {
                    'roc_auc': {'figure': roc_fig, 'ci_lo': roc_lo, 'ci_hi': 0.90},
                    'within_pair_accuracy': {'figure': wpa_fig, 'ci_lo': 0.50, 'ci_hi': 0.90},
                }
                for a in mod.EVAL_ARMS
            }
            diffs = {
                k: {'delta_roc_auc': {'figure': 0.0, 'ci_lo': delta_lo, 'ci_hi': 0.10}}
                for k in (
                    'combined_all_oof_minus_bge_genre_profile_dist',
                    'combined_all_oof_minus_rg04_surface_features_logreg_oof',
                    'bge_doc_centred_logreg_oof_minus_bge_genre_profile_dist',
                    'bge_corpus_vs_llm_logreg_oof_minus_bge_genre_profile_dist',
                )
            }
            return {'arms': arms, 'paired_diffs': diffs}

        # 1. Baseline null
        v0 = mod.evaluate_verdicts(_blank_eval(), _blank_eval())
        self.assertEqual(v0['g06_register_bar_verdict'], 'below_g06_bar')
        self.assertEqual(v0['g06_topic_confound_verdict'], 'topic_dominated_or_null')
        self.assertEqual(v0['g06_arm_comparison_verdict'], 'profile_or_surface_competitive_or_mixed')

        # 2. Same-generator only + partially topic confounded + classifier beats profile
        same2 = _blank_eval()
        same2['arms']['bge_corpus_vs_llm_logreg_oof']['roc_auc'] = {'figure': 0.82, 'ci_lo': 0.76, 'ci_hi': 0.88}
        cross2 = _blank_eval()
        cross2['arms']['bge_doc_centred_logreg_oof']['roc_auc'] = {'figure': 0.68, 'ci_lo': 0.58, 'ci_hi': 0.78}
        cross2['paired_diffs']['bge_doc_centred_logreg_oof_minus_bge_genre_profile_dist']['delta_roc_auc']['ci_lo'] = 0.02
        v2 = mod.evaluate_verdicts(same2, cross2)
        self.assertEqual(v2['g06_register_bar_verdict'], 'clears_g06_bar_same_generator_only')
        self.assertEqual(v2['g06_topic_confound_verdict'], 'partially_topic_confounded')
        self.assertEqual(v2['g06_arm_comparison_verdict'], 'classifier_beats_profile_distance')

        # 3. Cross-generator clears bar + style survives topic removal + combined beats profile & surface
        same3 = _blank_eval()
        same3['arms']['combined_all_oof']['roc_auc'] = {'figure': 0.85, 'ci_lo': 0.79, 'ci_hi': 0.91}
        cross3 = _blank_eval()
        cross3['arms']['combined_all_oof']['roc_auc'] = {'figure': 0.83, 'ci_lo': 0.77, 'ci_hi': 0.89}
        cross3['arms']['combined_all_oof']['within_pair_accuracy'] = {'figure': 0.80, 'ci_lo': 0.74, 'ci_hi': 0.86}
        cross3['paired_diffs']['combined_all_oof_minus_bge_genre_profile_dist']['delta_roc_auc']['ci_lo'] = 0.05
        cross3['paired_diffs']['combined_all_oof_minus_rg04_surface_features_logreg_oof']['delta_roc_auc']['ci_lo'] = 0.03
        v3 = mod.evaluate_verdicts(same3, cross3)
        self.assertEqual(v3['g06_register_bar_verdict'], 'clears_g06_bar_cross_generator')
        self.assertEqual(v3['g06_topic_confound_verdict'], 'style_survives_topic_removal')
        self.assertEqual(v3['g06_arm_comparison_verdict'], 'combined_beats_profile_and_surface')

        # 4. Fail-closed on None / NaN / inf / bool
        for bad in (None, float('nan'), float('inf'), True):
            same_b = _blank_eval(roc_fig=bad, roc_lo=bad, wpa_fig=bad, delta_lo=bad)
            cross_b = _blank_eval(roc_fig=bad, roc_lo=bad, wpa_fig=bad, delta_lo=bad)
            vb = mod.evaluate_verdicts(same_b, cross_b)
            self.assertEqual(vb['g06_register_bar_verdict'], 'below_g06_bar')
            self.assertEqual(vb['g06_topic_confound_verdict'], 'topic_dominated_or_null')
            self.assertEqual(vb['g06_arm_comparison_verdict'], 'profile_or_surface_competitive_or_mixed')


if __name__ == '__main__':
    unittest.main()
