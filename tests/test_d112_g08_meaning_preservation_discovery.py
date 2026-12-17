"""Tests for MV-107 Step 1: D-112 G-08 Meaning-Preservation Discovery."""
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

from experiments import d112_g08_meaning_preservation_discovery as mod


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
    """Create minimal unparseable upstream files for Step-1 raw-byte freeze testing."""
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


def _build_synthetic_corpus(root: Path, *, n_docs: int = 10, sents_per_doc: int = 14, dim: int = 16) -> dict:
    """Build a synthetic MV-84 + MV-92 + v3_units + BGE-M3 fixture for Step-2 pipeline tests."""
    rng = np.random.default_rng(107999)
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

    table_lines: list[str] = []
    sec_lines: list[str] = []
    unit_lines: list[str] = []
    role_probs_list: list[np.ndarray] = []
    orig_vecs_list: list[np.ndarray] = []
    text_to_eval_idx: dict[str, int] = {}
    eval_idx_counter = 0

    for d_idx in range(n_docs):
        doc_id = f'synth_doc_{d_idx:02d}'
        fold = d_idx % 5
        sec_id = f'sec_{d_idx:02d}_0'
        frame_sents: list[str] = []
        for s_idx in range(sents_per_doc):
            if s_idx == sents_per_doc - 1:
                role_idx = 8
                text = (
                    f'This synthetic appendix note {s_idx} in document {d_idx} '
                    f'is long enough to pass word count but carries an outside role.'
                )
            elif s_idx == sents_per_doc - 2:
                role_idx = s_idx % 8
                text = 'Too short.'
            elif s_idx == sents_per_doc - 3:
                role_idx = s_idx % 8
                text = (
                    f'Supplementary tables for trial {s_idx} are archived at https://example.org/t{s_idx} '
                    f'with complete checksums and laboratory metadata.'
                )
            elif s_idx % 2 == 0:
                # Quantity-bearing eligible sentence
                role_idx = s_idx % 8
                val = 12 + d_idx + s_idx
                text = (
                    f'In experiment {d_idx}, heating the sample increased viscosity by {val} % '
                    f'across {4 + (s_idx % 3)} laboratory trials, which may indicate a modest effect.'
                )
            else:
                # Non-quantity eligible sentence (unique per doc/sentence without introducing digits)
                role_idx = s_idx % 8
                tag_d = chr(ord('a') + (d_idx % 26))
                tag_s = chr(ord('a') + (s_idx % 26))
                text = (
                    f'In synthetic cohort {tag_d}{tag_s}, gentle cooling appears to stabilize the polymer '
                    f'membrane during extended operation under controlled chamber conditions.'
                )
            frame_sents.append(text)
            text_to_eval_idx[text] = eval_idx_counter
            table_lines.append(json.dumps({
                'doc': doc_id,
                'section': sec_id,
                'sentence': s_idx,
                'fold': fold,
            }))
            unit_lines.append(json.dumps({'doc': doc_id, 'text': text}))
            probs = np.full(9, 0.02, dtype=np.float64)
            probs[role_idx] = 0.84
            role_probs_list.append(probs)

            v = rng.normal(size=dim)
            v /= np.linalg.norm(v)
            orig_vecs_list.append(v.astype(np.float32))
            eval_idx_counter += 1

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
        'bge_mat': bge_mat,
        'text_to_eval_idx': text_to_eval_idx,
        'dim': dim,
    }


def _make_synthetic_encoder(
    bge_mat: np.ndarray,
    text_to_eval_idx: dict[str, int],
    rewrite_to_orig_idx: dict[str, tuple[int, bool]],
    dim: int,
    *,
    corrupt_orig: bool = False,
):
    """Deterministic synthetic BGE-M3 encoder: high cosine for preserved, lower cosine for broken."""
    def _encode(texts: list[str], bge_dir: Path, device: str, batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            if txt in text_to_eval_idx:
                v = bge_mat[text_to_eval_idx[txt]].astype(np.float64).copy()
                if corrupt_orig:
                    v = -v
                out[i] = v.astype(np.float32)
            else:
                orig_idx, is_preserve = rewrite_to_orig_idx[txt]
                base = bge_mat[orig_idx].astype(np.float64)
                seed = abs(hash(txt)) % (2**31 - 1)
                orth = np.random.default_rng(seed).normal(size=dim)
                orth -= np.dot(orth, base) * base
                n_orth = np.linalg.norm(orth)
                if n_orth > 1e-12:
                    orth /= n_orth
                if is_preserve:
                    v = 0.96 * base + 0.28 * orth
                else:
                    v = 0.62 * base + 0.78 * orth
                v /= np.linalg.norm(v)
                out[i] = v.astype(np.float32)
        return out

    return _encode


class _LoopbackHandler(BaseHTTPRequestHandler):
    """Mock OpenAI-compatible gateway serving both generate and blinded verify requests."""

    mode = 'ok'
    call_count = 0
    seen_verify_prompts: list[str] = []

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(length).decode('utf-8'))
        _LoopbackHandler.call_count += 1
        user_msg = body['messages'][-1]['content']

        if '<<<ORIGINAL>>>' in user_msg and '<<<REWRITTEN>>>' in user_msg:
            _LoopbackHandler.seen_verify_prompts.append(user_msg)
            s1 = user_msg.find('<<<ORIGINAL>>>') + len('<<<ORIGINAL>>>')
            e1 = user_msg.find('<<</ORIGINAL>>>')
            s2 = user_msg.find('<<<REWRITTEN>>>') + len('<<<REWRITTEN>>>')
            e2 = user_msg.find('<<</REWRITTEN>>>')
            orig = user_msg[s1:e1].strip()
            rew = user_msg[s2:e2].strip()

            if _LoopbackHandler.mode == 'verify_extra_key':
                obj = {
                    'forward_entails': True,
                    'backward_entails': True,
                    'meaning_preserved': True,
                    'drift_severity': 0,
                    'drift_type': 'none',
                    'unexpected_key': 'bad',
                }
            else:
                low_rew = rew.lower()
                is_broken = any(
                    marker in low_rew
                    for marker in ('did not', 'never', 'always without exception', 'decreased', '999 %', 'reduced')
                )
                if is_broken:
                    obj = {
                        'forward_entails': False,
                        'backward_entails': False,
                        'meaning_preserved': False,
                        'drift_severity': 3,
                        'drift_type': 'polarity_or_hedge_flip',
                    }
                else:
                    obj = {
                        'forward_entails': True,
                        'backward_entails': True,
                        'meaning_preserved': True,
                        'drift_severity': 0,
                        'drift_type': 'none',
                    }
            content = f'<think>Comparing original and rewritten sentence.</think>\n{json.dumps(obj)}'
        else:
            start = user_msg.find('<<<SENTENCE>>>')
            end = user_msg.find('<<</SENTENCE>>>')
            orig = user_msg[start + len('<<<SENTENCE>>>'):end].strip() if start != -1 and end != -1 else user_msg

            if _LoopbackHandler.mode == 'extra_key':
                obj = {'rewritten_sentence': 'Clearly put, ' + orig, 'extra': 1}
            elif _LoopbackHandler.mode == 'identical':
                obj = {'rewritten_sentence': orig}
            elif 'number_or_unit_drift' in user_msg:
                rew = 'In summary, ' + orig.replace('%', 'km').replace('14.5', '999')
                if rew == 'In summary, ' + orig:
                    rew = 'In summary, ' + orig + ' with 999 % drift.'
                obj = {'rewritten_sentence': rew}
            elif 'polarity_or_hedge_flip' in user_msg:
                rew = 'Clearly, ' + orig.replace('may indicate', 'did not indicate').replace('appears to', 'never')
                if rew == 'Clearly, ' + orig:
                    rew = 'Clearly, this did not occur: ' + orig
                obj = {'rewritten_sentence': rew}
            elif 'scope_or_qualifier_shift' in user_msg:
                rew = 'Always without exception, ' + orig.replace('modest', 'universal')
                obj = {'rewritten_sentence': rew}
            elif 'causal_or_direction_reversal' in user_msg:
                rew = 'Notably, ' + orig.replace('increased', 'decreased').replace('stabilize', 'reduced')
                if rew == 'Notably, ' + orig:
                    rew = 'Notably, the effect reduced the cause: ' + orig
                obj = {'rewritten_sentence': rew}
            else:
                rew = 'In plain terms, ' + orig.replace('controlled', 'regulated')
                obj = {'rewritten_sentence': rew}
            content = f'<think>Drafting rewrite for condition.</think>\n{json.dumps(obj)}'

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


class TestD112G08MeaningPreservationDiscovery(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self) -> None:
        """Step-1 freeze and verify-freeze hash raw bytes ONLY (0 np.load, 0 upstream JSON parse, 0 weight loads)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            up = _write_dummy_upstream(root)
            out = root / 'mv107-out'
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
            (up['bge_dir'] / 'pytorch_model.bin').write_bytes(b'TAMPERED')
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

    def test_build_pairs_deterministic_balanced_and_quantity_prerequisite(self) -> None:
        """build-pairs is deterministic, balanced 50/50 preserve/break, and enforces quantity prereq for number_or_unit_drift."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            syn = _build_synthetic_corpus(root, n_docs=10, sents_per_doc=14, dim=16)
            out1 = root / 'out1'
            out2 = root / 'out2'

            for out in (out1, out2):
                mod.freeze(
                    mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    out=out, record_path=None, expected_sha256=None,
                )
            m1 = mod.build_pairs(
                out=out1, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                record_path=None, expected_sha256=None,
                max_per_doc=8, max_pairs=80, min_sampled=40, min_docs=8,
            )
            m2 = mod.build_pairs(
                out=out2, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                record_path=None, expected_sha256=None,
                max_per_doc=8, max_pairs=80, min_sampled=40, min_docs=8,
            )
            self.assertEqual(m1['items'], m2['items'])
            self.assertEqual(m1['query_order'], m2['query_order'])
            self.assertEqual(m1['n_sampled'], 80)
            self.assertEqual(m1['counts_by_label']['preserve'], 40)
            self.assertEqual(m1['counts_by_label']['break'], 40)
            for st in mod.BREAK_SUBTYPES:
                self.assertEqual(m1['counts_by_subtype'][st], 10)

            for it in m1['items']:
                if it['target_subtype'] == 'number_or_unit_drift':
                    self.assertTrue(it['has_quantity'])
                    self.assertGreaterEqual(len(mod.sp04.extract_quantities(it['original_text'])), 1)
                self.assertTrue(mod.is_eligible_sentence(it['original_text'], it['mv84_role']))

    def test_generate_verify_loopback_guards_schema_blindness_resume_and_d089(self) -> None:
        """Loopback server tests for generate & verify: $GQ_MODEL guard, smoke, <think>, strict keys, blinded verify, resume, D-089."""
        server = HTTPServer(('127.0.0.1', 0), _LoopbackHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                syn = _build_synthetic_corpus(root, n_docs=10, sents_per_doc=14, dim=16)
                out = root / 'mv107-out'
                mod.freeze(
                    mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    out=out, record_path=None, expected_sha256=None,
                )
                manifest = mod.build_pairs(
                    out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None,
                    max_per_doc=8, max_pairs=40, min_sampled=24, min_docs=8,
                )

                # Guard check: missing GQ_LEASE / GQ_MODEL refuses when allow_loopback_test=False
                with mock.patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(SystemExit):
                        mod.generate(
                            'qwen4_35b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                            units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                            record_path=None, expected_sha256=None,
                            base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=False,
                        )

                # Strict JSON extra-key refusal in smoke
                _LoopbackHandler.mode = 'extra_key'
                with self.assertRaises(SystemExit):
                    mod.generate(
                        'qwen4_35b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None,
                        base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                    )

                # Smoke validity refusal when generator returns verbatim identical sentence
                _LoopbackHandler.mode = 'identical'
                with self.assertRaises(SystemExit):
                    mod.generate(
                        'qwen4_35b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None,
                        base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                    )

                # Normal generate for qwen4_35b + resume check
                _LoopbackHandler.mode = 'ok'
                _LoopbackHandler.call_count = 0
                s1 = mod.generate(
                    'qwen4_35b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                )
                self.assertEqual(s1['n_total'], 40)
                self.assertEqual(s1['n_valid'], 40)
                self.assertGreaterEqual(s1['valid_rate'], 0.85)

                # Resume: 0 new requests
                calls_before = _LoopbackHandler.call_count
                s1_res = mod.generate(
                    'qwen4_35b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                )
                self.assertEqual(_LoopbackHandler.call_count, calls_before)
                self.assertEqual(s1_res['items_skipped_resume'], 40)

                # Verify strict extra-key refusal in verify smoke
                _LoopbackHandler.mode = 'verify_extra_key'
                with self.assertRaises(SystemExit):
                    mod.verify(
                        'qwen38_27b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None,
                        base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                    )

                # Normal cross-model verify (qwen38_27b verifies qwen4_35b) + zero-leakage prompt check
                _LoopbackHandler.mode = 'ok'
                _LoopbackHandler.seen_verify_prompts = []
                vs = mod.verify(
                    'qwen38_27b', out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None,
                    base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                )
                self.assertEqual(vs['generator_arm'], 'qwen4_35b')
                self.assertEqual(vs['verifier_arm'], 'qwen38_27b')
                self.assertEqual(vs['n_ok'], 40)
                self.assertGreater(len(_LoopbackHandler.seen_verify_prompts), 0)
                forbidden_tokens = [
                    'synth_doc_', 'sec_00_', 'propose_or_recommend', 'report_finding_or_observation',
                    'number_or_unit_drift', 'polarity_or_hedge_flip', 'scope_or_qualifier_shift',
                    'causal_or_direction_reversal', 'meaning_preserving', 'qwen4_35b', 'qwen38_27b',
                ]
                for vp in _LoopbackHandler.seen_verify_prompts:
                    for tok in forbidden_tokens:
                        self.assertNotIn(tok, vp)

                # D-089 unload helper
                cmd_u = mod.build_d089_unload_command('qwen38_27b', out=out)
                self.assertIn('qwen3\\.8-27b-hq', cmd_u)
                self.assertIn('MV-107', cmd_u)
                self.assertIn('/api/models/unload/', cmd_u)
        finally:
            server.shutdown()
            server.server_close()

    def test_end_to_end_synthetic_embed_evaluate_oof_isolation_and_guards(self) -> None:
        """End-to-end embed-pairs parity check + evaluate() (all 6 arms, OOF fold perturbation, guards, 4-subtype recall, silent filter)."""
        server = HTTPServer(('127.0.0.1', 0), _LoopbackHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                syn = _build_synthetic_corpus(root, n_docs=10, sents_per_doc=14, dim=16)
                out = root / 'mv107-out'
                mod.freeze(
                    mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    out=out, record_path=None, expected_sha256=None,
                )
                manifest = mod.build_pairs(
                    out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None,
                    max_per_doc=8, max_pairs=80, min_sampled=40, min_docs=8,
                )

                _LoopbackHandler.mode = 'ok'
                for arm in mod.MODEL_ARMS:
                    mod.generate(
                        arm, out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None,
                        base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                    )
                for varm in mod.MODEL_ARMS:
                    mod.verify(
                        varm, out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None,
                        base_url=f'http://127.0.0.1:{port}/v1', allow_loopback_test=True, backoff_base=0.0,
                    )

                # Build rewrite -> (eval_idx, is_preserve) map for synthetic encoder
                rew_map: dict[str, tuple[int, bool]] = {}
                items_by_id = {it['item_id']: it for it in manifest['items']}
                for arm in mod.MODEL_ARMS:
                    for row in mod.ood._read_jsonl(out / f'generated_{arm}.jsonl', f'generated_{arm}.jsonl'):
                        if row.get('valid'):
                            it = items_by_id[row['item_id']]
                            rew_map[row['rewritten_sentence']] = (
                                int(it['eval_idx']),
                                it['target_label'] == 'preserve',
                            )

                # Parity check refusal when original embeddings diverge from pinned mv92
                bad_enc = _make_synthetic_encoder(
                    syn['bge_mat'], syn['text_to_eval_idx'], rew_map, syn['dim'], corrupt_orig=True,
                )
                with self.assertRaises(SystemExit):
                    mod.embed_pairs(
                        out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None, encoder_fn=bad_enc,
                    )

                good_enc = _make_synthetic_encoder(
                    syn['bge_mat'], syn['text_to_eval_idx'], rew_map, syn['dim'], corrupt_orig=False,
                )
                emb = mod.embed_pairs(
                    out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None, encoder_fn=good_enc,
                )
                self.assertTrue(emb['parity_ok'])

                res = mod.evaluate(
                    out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                    units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                    record_path=None, expected_sha256=None, bootstrap_draws=50,
                )
                self.assertEqual(set(res['pooled']['arms'].keys()), set(mod.EVAL_ARMS))
                self.assertIn('qwen4_pairs_judged_by_qwen38', res)
                self.assertIn('qwen38_pairs_judged_by_qwen4', res)
                for arm in mod.EVAL_ARMS:
                    arm_m = res['pooled']['arms'][arm]
                    self.assertIn('balanced_accuracy', arm_m)
                    self.assertIn('roc_auc', arm_m)
                    self.assertIn('pr_auc', arm_m)
                    self.assertIn('tpr', arm_m)
                    self.assertIn('tnr', arm_m)
                    self.assertIn('flagged_precision', arm_m)
                    self.assertEqual(set(arm_m['per_subtype_break_recall'].keys()), set(mod.BREAK_SUBTYPES))
                self.assertIn('silent_filter_calibration', res['qwen4_pairs_judged_by_qwen38'])
                self.assertEqual(
                    set(res['verdicts'].keys()),
                    {'g08_meaning_bar_verdict', 'g08_fast_vs_slow_verdict', 'g08_subtype_coverage_verdict'},
                )

                # 5-fold doc-held-out OOF isolation check (perturbing fold 0 cannot affect fold 0's own training)
                n_s = 60
                rng = np.random.default_rng(77)
                folds = np.asarray([i % 5 for i in range(n_s)], dtype=np.int64)
                y = np.asarray([(i // 5) % 2 for i in range(n_s)], dtype=np.int8)
                bge_cos = np.where(y == 1, 0.92, 0.65) + rng.normal(0, 0.05, size=n_s)
                surf = rng.normal(0, 1.0, size=(n_s, 6))
                surf[:, 5] = y.astype(np.float64)
                llm_sc = np.where(y == 1, 0.90, 0.15) + rng.normal(0, 0.05, size=n_s)
                llm_sc = np.clip(llm_sc, 0.0, 1.0)
                sc_base = mod._score_dataset_oof(bge_cos, surf, llm_sc, y, folds, n_folds=5)

                # Perturb fold 0 labels/features -> fold 0's OOF model was trained ONLY on folds 1..4,
                # so fold 0's model weights and thresholds are unchanged; thus if we perturb ONLY fold 0's y,
                # fold 0's OOF scores and preds must be IDENTICAL!
                y_pert = y.copy()
                y_pert[folds == 0] = 1 - y_pert[folds == 0]
                sc_pert = mod._score_dataset_oof(bge_cos, surf, llm_sc, y_pert, folds, n_folds=5)
                f0 = folds == 0
                for arm in mod.EVAL_ARMS:
                    np.testing.assert_allclose(sc_base[arm]['score'][f0], sc_pert[arm]['score'][f0], atol=1e-12)
                    np.testing.assert_array_equal(sc_base[arm]['pred'][f0], sc_pert[arm]['pred'][f0])

                # Fail-closed valid_rate < 0.85 and non-finite valid_rate guards
                sum_p = out / 'generate_summary_qwen4_35b.json'
                orig_sum = json.loads(sum_p.read_text(encoding='utf-8'))
                for bad_vr in (0.80, float('nan'), True, None):
                    tampered = dict(orig_sum)
                    tampered['valid_rate'] = bad_vr
                    sum_p.write_text(json.dumps(tampered), encoding='utf-8')
                    with self.assertRaises(SystemExit):
                        mod.evaluate(
                            out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                            units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                            record_path=None, expected_sha256=None, bootstrap_draws=10,
                        )
                # Restore and test freeze_sha256 mismatch guard
                tampered_sha = dict(orig_sum)
                tampered_sha['freeze_sha256'] = '0' * 64
                sum_p.write_text(json.dumps(tampered_sha), encoding='utf-8')
                with self.assertRaises(SystemExit):
                    mod.evaluate(
                        out=out, mv84_dir=syn['mv84_dir'], mv92_dir=syn['mv92_dir'],
                        units_path=syn['units_path'], bge_dir=syn['bge_dir'],
                        record_path=None, expected_sha256=None, bootstrap_draws=10,
                    )
        finally:
            server.shutdown()
            server.server_close()

    def test_evaluate_verdicts_all_branches_and_nonfinite_safety(self) -> None:
        """Every verdict branch across all 3 axes plus None/NaN/inf/bool fail-closed safety."""
        def _mk_pooled(
            arm_bal: dict[str, tuple[object, object]],
            arm_roc: dict[str, object],
            diffs: dict[str, tuple[object, object]],
            sub_recalls: dict[str, dict[str, object]],
        ) -> dict:
            arms_d = {}
            for a in mod.EVAL_ARMS:
                bf, blo = arm_bal.get(a, (0.50, 0.40))
                rf = arm_roc.get(a, 0.50)
                sr = sub_recalls.get(a, {st: 0.50 for st in mod.BREAK_SUBTYPES})
                arms_d[a] = {
                    'balanced_accuracy': {'figure': bf, 'ci_lo': blo, 'ci_hi': 0.99, 'n_boot': 2000},
                    'roc_auc': {'figure': rf, 'ci_lo': 0.40, 'ci_hi': 0.99, 'n_boot': 2000},
                    'per_subtype_break_recall': {
                        st: {'figure': sr.get(st, 0.50), 'ci_lo': 0.30, 'ci_hi': 0.99, 'n_boot': 2000}
                        for st in mod.BREAK_SUBTYPES
                    },
                }
            diffs_d = {}
            for key, _, _ in mod.PAIRED_DIFF_SPECS:
                db_lo, dr_lo = diffs.get(key, (-0.10, -0.10))
                diffs_d[key] = {
                    'delta_balanced_accuracy': {'figure': 0.0, 'ci_lo': db_lo, 'ci_hi': 0.1, 'n_boot': 2000},
                    'delta_roc_auc': {'figure': 0.0, 'ci_lo': dr_lo, 'ci_hi': 0.1, 'n_boot': 2000},
                }
            return {'arms': arms_d, 'paired_diffs': diffs_d}

        # Branch 1: clears_g08_bar_cross_model + fast_clears_or_matches_slow + all_four_subtypes_detected
        p1 = _mk_pooled(
            arm_bal={'combined_fast_sp04_bge_surface_oof': (0.86, 0.81)},
            arm_roc={'combined_fast_sp04_bge_surface_oof': 0.92},
            diffs={},
            sub_recalls={'combined_fast_sp04_bge_surface_oof': {st: 0.80 for st in mod.BREAK_SUBTYPES}},
        )
        v1 = mod.evaluate_verdicts(p1)
        self.assertEqual(v1['g08_meaning_bar_verdict'], 'clears_g08_bar_cross_model')
        self.assertEqual(v1['g08_fast_vs_slow_verdict'], 'fast_clears_or_matches_slow')
        self.assertEqual(v1['g08_subtype_coverage_verdict'], 'all_four_subtypes_detected')

        # Branch 2: moderate_signal_below_g08_bar + slow_beats_fast_significantly + partial_subtype_blind_spot
        p2 = _mk_pooled(
            arm_bal={
                'combined_fast_sp04_bge_surface_oof': (0.72, 0.66),
                'combined_all_cross_model_oof': (0.78, 0.72),
            },
            arm_roc={'combined_all_cross_model_oof': 0.84},
            diffs={
                'combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof': (-0.08, -0.08),
                'combined_all_cross_model_oof_minus_combined_fast_sp04_bge_surface_oof': (0.03, 0.04),
            },
            sub_recalls={
                'combined_all_cross_model_oof': {
                    'polarity_or_hedge_flip': 0.82,
                    'scope_or_qualifier_shift': 0.78,
                    'causal_or_direction_reversal': 0.60,
                    'number_or_unit_drift': 0.90,
                },
            },
        )
        v2 = mod.evaluate_verdicts(p2)
        self.assertEqual(v2['g08_meaning_bar_verdict'], 'moderate_signal_below_g08_bar')
        self.assertEqual(v2['g08_fast_vs_slow_verdict'], 'slow_beats_fast_significantly')
        self.assertEqual(v2['g08_subtype_coverage_verdict'], 'partial_subtype_blind_spot')

        # Branch 3: below_g08_bar + mixed_or_inconclusive + weak_subtype_detection
        p3 = _mk_pooled(
            arm_bal={'combined_fast_sp04_bge_surface_oof': (0.62, 0.55)},
            arm_roc={'combined_fast_sp04_bge_surface_oof': 0.68},
            diffs={
                'combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof': (-0.05, -0.05),
                'combined_all_cross_model_oof_minus_combined_fast_sp04_bge_surface_oof': (-0.01, 0.02),
            },
            sub_recalls={
                'combined_fast_sp04_bge_surface_oof': {
                    'polarity_or_hedge_flip': 0.50,
                    'scope_or_qualifier_shift': 0.45,
                    'causal_or_direction_reversal': 0.40,
                    'number_or_unit_drift': 0.80,
                },
            },
        )
        v3 = mod.evaluate_verdicts(p3)
        self.assertEqual(v3['g08_meaning_bar_verdict'], 'below_g08_bar')
        self.assertEqual(v3['g08_fast_vs_slow_verdict'], 'mixed_or_inconclusive')
        self.assertEqual(v3['g08_subtype_coverage_verdict'], 'weak_subtype_detection')

        # Fast matches slow via delta_bal_acc.ci_lo >= -0.03 even when fast bal_acc < 0.80
        p4 = _mk_pooled(
            arm_bal={'combined_fast_sp04_bge_surface_oof': (0.76, 0.71)},
            arm_roc={'combined_fast_sp04_bge_surface_oof': 0.80},
            diffs={
                'combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof': (-0.02, -0.02),
            },
            sub_recalls={},
        )
        v4 = mod.evaluate_verdicts(p4)
        self.assertEqual(v4['g08_fast_vs_slow_verdict'], 'fast_clears_or_matches_slow')

        # Fail-closed on None / NaN / inf / bool
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            pb = _mk_pooled(
                arm_bal={'combined_fast_sp04_bge_surface_oof': (bad, bad)},
                arm_roc={'combined_fast_sp04_bge_surface_oof': bad},
                diffs={
                    'combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof': (bad, bad),
                    'combined_all_cross_model_oof_minus_combined_fast_sp04_bge_surface_oof': (bad, bad),
                    'llm_bidir_entailment_cross_model_minus_combined_fast_sp04_bge_surface_oof': (bad, bad),
                },
                sub_recalls={
                    'combined_fast_sp04_bge_surface_oof': {st: bad for st in mod.BREAK_SUBTYPES},
                },
            )
            vb = mod.evaluate_verdicts(pb)
            self.assertEqual(vb['g08_meaning_bar_verdict'], 'below_g08_bar')
            self.assertEqual(vb['g08_fast_vs_slow_verdict'], 'mixed_or_inconclusive')
            self.assertEqual(vb['g08_subtype_coverage_verdict'], 'weak_subtype_detection')


if __name__ == '__main__':
    unittest.main()
