"""Tests for MV-96 Step 1: D-112 Slow-Layer Local LLM Verifier Scaling & Two-Model Ensemble."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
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

from experiments import d112_slow_verifier_scaling as scaling
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_two_layer_slow_verifier import _build_synthetic_mv94_fixture


def _build_synthetic_mv96_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    seed: int = 96901,
) -> dict:
    """Build synthetic upstream MV-94/MV-84/MV-91/MV-93 fixture for MV-96 tests."""
    mv96_out = root / 'mv96-r313'
    record_path = root / 'mv96_prereg.json'

    if opaque_bytes_for_blindness:
        mv94_dir = root / 'mv94-r313'
        mv84_dir = root / 'mv84-r313'
        mv91_dir = root / 'mv91-r313'
        mv93_dir = root / 'mv93-r313'
        for d in (mv94_dir, mv84_dir, mv91_dir, mv93_dir):
            d.mkdir(parents=True, exist_ok=True)

        expected_sha256: dict[str, dict[str, str]] = {
            'mv94': {},
            'mv84': {},
            'mv91': {},
            'mv93': {},
        }
        # Deliberately write opaque non-JSON binary bytes to prove freeze/verify-freeze
        # NEVER parse any upstream file and ONLY hash raw bytes.
        for name in scaling.MV94_PINNED_FILES:
            p = mv94_dir / name
            p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_MV94_' + name.encode('utf-8'))
            expected_sha256['mv94'][name] = _sha256_file(p)
        for name in scaling.MV84_PINNED_FILES:
            p = mv84_dir / name
            p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_MV84_' + name.encode('utf-8'))
            expected_sha256['mv84'][name] = _sha256_file(p)
        p91 = mv91_dir / 'results.json'
        p91.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_MV91_RESULTS')
        expected_sha256['mv91']['results.json'] = _sha256_file(p91)
        p93 = mv93_dir / 'results.json'
        p93.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_MV93_RESULTS')
        expected_sha256['mv93']['results.json'] = _sha256_file(p93)

        return {
            'mv94_dir': mv94_dir,
            'mv84_dir': mv84_dir,
            'mv91_results_path': p91,
            'mv93_results_path': p93,
            'mv96_out': mv96_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build a full runnable MV-94 fixture (with real synthetic funnel_manifest, journals, results.json)
    fx94 = _build_synthetic_mv94_fixture(
        root,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        seed=seed,
        run_mv91_and_mv93_for_parity=False,
    )
    # Adjust MV-84 predictions.npz so Part B has both B1 and B2 items
    npz_path = fx94['mv84_dir'] / 'predictions.npz'
    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k], copy=True) for k in data.files}
    role_idx_finding = 5
    role_idx_method = 4
    n_total = arrays['shared__role'].shape[1]
    for g in range(n_total):
        in_sec = g % 9
        p_local = in_sec // 3
        s_local = in_sec % 3
        arrays['shared__role'][:, g, :] = 0.01
        for mk in arrays:
            if mk.startswith('shared__') and mk != 'shared__role':
                arrays[mk][:, g, 0] = 0.95
                arrays[mk][:, g, 1] = 0.05
        if p_local == 0:
            arrays['shared__role'][:, g, role_idx_finding] = 0.92
        elif p_local == 1:
            arrays['shared__role'][:, g, role_idx_finding] = 0.92
            if s_local == 2:
                arrays['shared__cites_source'][:, g, 0] = 0.08
                arrays['shared__cites_source'][:, g, 1] = 0.92
                arrays['shared__quantified'][:, g, 0] = 0.10
                arrays['shared__quantified'][:, g, 1] = 0.90
        else:
            arrays['shared__role'][:, g, role_idx_method] = 0.92
    np.savez(npz_path, **arrays)
    fx94['expected_sha256']['mv84']['predictions.npz'] = _sha256_file(npz_path)

    slow.freeze(
        mv84_dir=fx94['mv84_dir'],
        mv90_results_path=fx94['mv90_results_path'],
        mv91_results_path=fx94['mv91_results_path'],
        mv93_results_path=fx94['mv93_results_path'],
        units_path=fx94['units_path'],
        vectors_dir=fx94['vectors_dir'],
        out=fx94['mv94_out'],
        record_path=fx94['record_path'],
        expected_sha256=fx94['expected_sha256'],
    )
    manifest = slow.build_funnel(
        out=fx94['mv94_out'],
        mv84_dir=fx94['mv84_dir'],
        mv90_results_path=fx94['mv90_results_path'],
        mv91_results_path=fx94['mv91_results_path'],
        mv93_results_path=fx94['mv93_results_path'],
        units_path=fx94['units_path'],
        vectors_dir=fx94['vectors_dir'],
        record_path=fx94['record_path'],
        expected_sha256=fx94['expected_sha256'],
    )

    # Write synthetic MV-94 gemma-26b journals (moderate accuracy so stronger models can improve on it)
    rng = np.random.default_rng(seed + 11)
    with (fx94['mv94_out'] / 'part_a_journal.jsonl').open('w', encoding='utf-8') as jf:
        for it in manifest['part_a']['funnel_items']:
            is_pos = it['y'] == 1
            sc = int(rng.integers(3, 5)) if is_pos else int(rng.integers(1, 4))
            row = {
                'item_id': it['item_id'],
                'part': 'A',
                'status': 'ok',
                'parsed': {
                    'misplaced': sc >= 4,
                    'score': sc,
                    'better_paragraph': it['true_home_paragraph'] if (sc >= 4 and is_pos) else None,
                },
                'attempts': 1,
                'schema_fallback': False,
                'parse_repaired': False,
                'model': 'c0.gemma-26b',
                'lease_id': 'test-gemma',
            }
            jf.write(json.dumps(row) + '\n')

    with (fx94['mv94_out'] / 'part_b_journal.jsonl').open('w', encoding='utf-8') as jf:
        for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']:
            is_abl = it.get('condition') == 'ablated'
            sev = 3 if is_abl else 2
            row = {
                'item_id': it['item_id'],
                'part': 'B',
                'status': 'ok',
                'parsed': {
                    'unsupported': bool(is_abl),
                    'severity': sev,
                    'reason_code': 'empirical_claim_no_citation_or_data' if is_abl else 'supported_in_paragraph',
                },
                'attempts': 1,
                'schema_fallback': False,
                'parse_repaired': False,
                'model': 'c0.gemma-26b',
                'lease_id': 'test-gemma',
            }
            jf.write(json.dumps(row) + '\n')

    _write_json(
        fx94['mv94_out'] / 'verify_summary.json',
        {'row': 'MV-94', 'gate': slow.GATE, 'model': 'c0.gemma-26b', 'smoke_ok': True, 'items_failed': 0},
    )
    mv94_res = slow.evaluate(
        out=fx94['mv94_out'],
        mv84_dir=fx94['mv84_dir'],
        mv90_results_path=fx94['mv90_results_path'],
        mv91_results_path=fx94['mv91_results_path'],
        mv93_results_path=fx94['mv93_results_path'],
        units_path=fx94['units_path'],
        vectors_dir=fx94['vectors_dir'],
        record_path=fx94['record_path'],
        expected_sha256=fx94['expected_sha256'],
        bootstrap_draws=20,
        check_parity=False,
    )

    expected_sha256 = {
        'mv94': {name: _sha256_file(fx94['mv94_out'] / name) for name in scaling.MV94_PINNED_FILES},
        'mv84': {name: _sha256_file(fx94['mv84_dir'] / name) for name in scaling.MV84_PINNED_FILES},
        'mv91': {'results.json': _sha256_file(fx94['mv91_results_path'])},
        'mv93': {'results.json': _sha256_file(fx94['mv93_results_path'])},
    }
    return {
        'mv94_dir': fx94['mv94_out'],
        'mv84_dir': fx94['mv84_dir'],
        'mv91_results_path': fx94['mv91_results_path'],
        'mv93_results_path': fx94['mv93_results_path'],
        'mv96_out': mv96_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'manifest': manifest,
        'mv94_results': mv94_res,
    }


def _start_fake_llm_server(handler_fn):
    state = {'requests': []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            state['requests'].append({'path': self.path, 'body': body, 'headers': dict(self.headers)})
            status, payload = handler_fn(len(state['requests']), body)
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f'http://127.0.0.1:{port}', state


class TestMV96SlowVerifierScaling(unittest.TestCase):
    def test_step1_blindness_hashes_opaque_bytes_only_and_never_parses_upstream(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv96_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = scaling.freeze(
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    out=fx['mv96_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = scaling.verify_freeze(
                    out=fx['mv96_out'],
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv96_out'].iterdir()), ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(set(frz['upstream_sha256']), {'mv94', 'mv84', 'mv91', 'mv93'})
            self.assertEqual(sum(len(v) for v in frz['upstream_sha256'].values()), 13)
            self.assertGreaterEqual(frz['llm_spec']['http_timeout_s'], 600.0)
            self.assertEqual(frz['llm_spec']['max_tokens_by_arm'], {'qwen38_27b': 4096, 'qwen4_35b': 16384})
            self.assertEqual(frz['model_arms']['qwen38_27b']['max_tokens'], 4096)
            self.assertEqual(frz['model_arms']['qwen4_35b']['max_tokens'], 16384)
            self.assertEqual(frz['prompts']['part_a_system'], slow.PART_A_SYSTEM_PROMPT)
            self.assertEqual(frz['prompts']['part_b_system'], slow.PART_B_SYSTEM_PROMPT)
            for arm in scaling.MODEL_ARMS:
                unload_cmd = frz['step2_commands'][f'd089_unload_{arm}']
                self.assertIn(f'verify_summary_{arm}.json', unload_cmd)
                self.assertIn('llm="$MODEL_ID"', unload_cmd)
                self.assertIn('grep -cE "llm=(c[02]\\.)?${base}( |$)"', unload_cmd)
                self.assertIn('$LLAMASWAP_URL/running', unload_cmd)

    def test_verify_freeze_tamper_detection_and_extra_step1_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv96_fixture(Path(td), opaque_bytes_for_blindness=True)
            scaling.freeze(
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                out=fx['mv96_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            stray = fx['mv96_out'] / 'stray.json'
            stray.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                scaling.verify_freeze(
                    out=fx['mv96_out'],
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            stray.unlink()

            # Mutate pinned funnel_manifest.json -> fail closed
            (fx['mv94_dir'] / 'funnel_manifest.json').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                scaling.verify_freeze(
                    out=fx['mv96_out'],
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_think_stripping_and_json_parse_edge_cases(self) -> None:
        # Braces inside <think> block must be stripped before JSON brace extraction
        raw1 = (
            '<think>Let me check {"misplaced": true, "score": 5} vs schema.</think>\n'
            '{"misplaced": false, "score": 1, "better_paragraph": null}'
        )
        obj1, rep1 = scaling._extract_json_object(raw1)
        self.assertEqual(obj1, {'misplaced': False, 'score': 1, 'better_paragraph': None})
        self.assertTrue(rep1)

        # Unclosed <think> block leaves nothing -> None
        obj2, _ = scaling._extract_json_object('<think>reasoning {"misplaced": true}')
        self.assertIsNone(obj2)

        # Leading text before </think> + fenced JSON
        raw3 = (
            'some hidden thought {"score": 0}</think>\n'
            '```json\n{"unsupported": true, "severity": 4, "reason_code": "causal_claim_unsubstantiated"}\n```'
        )
        obj3, rep3 = scaling._extract_json_object(raw3)
        self.assertEqual(
            obj3,
            {'unsupported': True, 'severity': 4, 'reason_code': 'causal_claim_unsubstantiated'},
        )
        self.assertTrue(rep3)

        # Clean JSON needs no repair
        obj4, rep4 = scaling._extract_json_object('{"misplaced": true, "score": 4, "better_paragraph": 2}')
        self.assertEqual(obj4, {'misplaced': True, 'score': 4, 'better_paragraph': 2})
        self.assertFalse(rep4)

    def test_verify_loopback_fake_llm_lease_guard_smoke_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv96_fixture(Path(td), n_docs=10, sections_per_doc=2, paras_per_sec=2)
            scaling.freeze(
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                out=fx['mv96_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # Fail-closed when GQ_LEASE_ID / GQ_MODEL missing and allow_loopback_test=False
            clean_env = {k: v for k, v in os.environ.items() if k not in ('GQ_LEASE_ID', 'GQ_LEASE', 'GQ_MODEL')}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with self.assertRaises(SystemExit):
                    scaling.verify(
                        model_arm='qwen38_27b',
                        out=fx['mv96_out'],
                        mv94_dir=fx['mv94_dir'],
                        mv84_dir=fx['mv84_dir'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv93_results_path=fx['mv93_results_path'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        allow_loopback_test=False,
                    )

            def _handler(call_n: int, body: dict):
                if 'response_format' in body:
                    return 400, {'error': {'message': 'json_schema unsupported'}}
                user_msg = body['messages'][-1]['content']
                if '<<<TARGET>>>' in user_msg:
                    return 200, {
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {
                                'content': (
                                    '<think>thinking {"score": 0}</think>\n'
                                    '{"misplaced": true, "score": 4, "better_paragraph": 1}'
                                ),
                            },
                        }],
                    }
                return 200, {
                    'choices': [{
                        'finish_reason': 'stop',
                        'message': {
                            'content': (
                                '<think>checking support</think>\n'
                                '{"unsupported": false, "severity": 1, "reason_code": "supported_in_paragraph"}'
                            ),
                        },
                    }],
                }

            server, base_url, state = _start_fake_llm_server(_handler)
            try:
                s1 = scaling.verify(
                    model_arm='qwen38_27b',
                    out=fx['mv96_out'],
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=base_url,
                    model='c0.qwen3.8-27b-hq',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertTrue(s1['smoke_ok'])
                self.assertEqual(s1['model_arm'], 'qwen38_27b')
                self.assertEqual(s1['items_failed'], 0)
                self.assertGreaterEqual(s1['schema_fallbacks'], 1)
                self.assertGreaterEqual(s1['parse_repairs'], 1)
                self.assertTrue((fx['mv96_out'] / 'part_a_qwen38_27b.jsonl').is_file())
                self.assertTrue((fx['mv96_out'] / 'part_b_qwen38_27b.jsonl').is_file())
                self.assertTrue((fx['mv96_out'] / 'verify_summary_qwen38_27b.json').is_file())
                n_reqs = len(state['requests'])
                self.assertGreater(n_reqs, 3)

                # Resume skips all completed items with 0 new requests
                s2 = scaling.verify(
                    model_arm='qwen38_27b',
                    out=fx['mv96_out'],
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=base_url,
                    model='c0.qwen3.8-27b-hq',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(state['requests']), n_reqs)
                self.assertEqual(s2['requests_sent'], 0)
                self.assertGreater(s2['items_skipped_resume'], 0)
            finally:
                server.shutdown()
                server.server_close()

    def test_evaluate_parity_oof_logistic_ensembles_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv96_fixture(Path(td), n_docs=10, sections_per_doc=3, paras_per_sec=3)
            scaling.freeze(
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                out=fx['mv96_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            manifest = fx['manifest']

            # Write synthetic journals for qwen38_27b (strong) and qwen4_35b (moderate)
            for arm, pos_score, neg_score, abl_sev, int_sev in (
                ('qwen38_27b', 5, 0, 5, 1),
                ('qwen4_35b', 4, 1, 4, 2),
            ):
                with (fx['mv96_out'] / f'part_a_{arm}.jsonl').open('w', encoding='utf-8') as jf:
                    for it in manifest['part_a']['funnel_items']:
                        is_pos = it['y'] == 1
                        sc = pos_score if is_pos else neg_score
                        jf.write(json.dumps({
                            'item_id': it['item_id'],
                            'part': 'A',
                            'status': 'ok',
                            'parsed': {
                                'misplaced': bool(is_pos),
                                'score': sc,
                                'better_paragraph': it['true_home_paragraph'] if is_pos else None,
                            },
                            'model': scaling.MODEL_ARM_SPECS[arm]['default_alias'],
                        }) + '\n')

                with (fx['mv96_out'] / f'part_b_{arm}.jsonl').open('w', encoding='utf-8') as jf:
                    for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']:
                        is_abl = it.get('condition') == 'ablated'
                        sev = abl_sev if is_abl else int_sev
                        jf.write(json.dumps({
                            'item_id': it['item_id'],
                            'part': 'B',
                            'status': 'ok',
                            'parsed': {
                                'unsupported': bool(is_abl),
                                'severity': sev,
                                'reason_code': (
                                    'empirical_claim_no_citation_or_data' if is_abl else 'supported_in_paragraph'
                                ),
                            },
                            'model': scaling.MODEL_ARM_SPECS[arm]['default_alias'],
                        }) + '\n')

            res = scaling.evaluate(
                out=fx['mv96_out'],
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertTrue(res['parity_check']['ok'])
            self.assertLessEqual(res['parity_check']['max_abs_diff'], scaling.PARITY_ATOL)
            self.assertGreater(res['parity_check']['checked_fields'], 0)

            pa = res['part_a_placement']
            for expected_arm in (
                'fast_bge_centred_loo',
                'slow_gemma_score',
                'slow_qwen38_27b',
                'slow_qwen4_35b',
                'ensemble_2m_qwen38_gemma',
                'ensemble_3m',
                'two_layer_gemma_26b_oof',
                'two_layer_qwen38_27b_oof',
                'two_layer_qwen4_35b_oof',
                'two_layer_ensemble_2m_qwen38_gemma_oof',
                'two_layer_ensemble_3m_oof',
            ):
                self.assertIn(expected_arm, pa['arms'])
            self.assertIn('slow_qwen38_27b_minus_slow_gemma_score', pa['paired_diffs_vs_gemma'])
            self.assertIn('ensemble_2m_qwen38_gemma_minus_slow_gemma_score', pa['paired_diffs_vs_gemma'])
            self.assertEqual(pa['target_paragraph_hit_rate']['qwen38_27b']['detected_positives']['rate'], 1.0)
            for oof_arm in (
                'two_layer_qwen38_27b_oof',
                'two_layer_qwen4_35b_oof',
                'two_layer_ensemble_2m_qwen38_gemma_oof',
                'two_layer_ensemble_3m_oof',
            ):
                for k in range(scaling.N_FOLDS):
                    self.assertTrue(pa['two_layer_oof_folds'][oof_arm][str(k)]['converged'])
                    self.assertLessEqual(
                        pa['two_layer_oof_folds'][oof_arm][str(k)]['grad_norm'],
                        scaling.LOGISTIC_GTOL,
                    )

            pb = res['part_b_unsupported']
            for b_arm in ('gemma_26b', 'qwen38_27b', 'qwen4_35b', 'ensemble_2m_qwen38_gemma', 'ensemble_3m'):
                self.assertIn(b_arm, pb['arms'])
                self.assertIn('b1_unperturbed', pb['arms'][b_arm])
                self.assertIn('b2_ablation', pb['arms'][b_arm])
            self.assertIn('qwen38_27b_minus_gemma_26b', pb['paired_diffs_vs_gemma'])
            self.assertIn('slow_scaling_placement_verdict', res['verdicts'])
            self.assertIn('slow_scaling_ablation_verdict', res['verdicts'])
            self.assertIn('slow_scaling_unsupported_verdict', res['verdicts'])

            # Fail-closed parity check if mv94 results.json figure is perturbed
            tampered_res = json.loads((fx['mv94_dir'] / 'results.json').read_text(encoding='utf-8'))
            tampered_res['part_a_placement']['arms']['slow_gemma_score']['pr_auc']['figure'] += 0.05
            _write_json(fx['mv94_dir'] / 'results.json', tampered_res)
            fx['expected_sha256']['mv94']['results.json'] = _sha256_file(fx['mv94_dir'] / 'results.json')
            # Re-freeze with tampered mv94 results so verify_freeze passes and parity check catches it
            (fx['mv96_out'] / 'results.json').unlink()
            for arm in scaling.MODEL_ARMS:
                (fx['mv96_out'] / f'part_a_{arm}.jsonl').rename(fx['mv96_out'].parent / f'tmp_a_{arm}.jsonl')
                (fx['mv96_out'] / f'part_b_{arm}.jsonl').rename(fx['mv96_out'].parent / f'tmp_b_{arm}.jsonl')
            scaling.freeze(
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                out=fx['mv96_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            for arm in scaling.MODEL_ARMS:
                (fx['mv96_out'].parent / f'tmp_a_{arm}.jsonl').rename(fx['mv96_out'] / f'part_a_{arm}.jsonl')
                (fx['mv96_out'].parent / f'tmp_b_{arm}.jsonl').rename(fx['mv96_out'] / f'part_b_{arm}.jsonl')
            with self.assertRaises(SystemExit):
                scaling.evaluate(
                    out=fx['mv96_out'],
                    mv94_dir=fx['mv94_dir'],
                    mv84_dir=fx['mv84_dir'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=20,
                )

    def test_evaluate_verdicts_all_exhaustive_branches(self) -> None:
        def _pa_arm(p50: float, r50: float, ff50: float) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _make_pa(overrides: dict[str, dict] | None = None, diff_overrides: dict[str, tuple[float, float]] | None = None) -> dict:
            arms = {name: _pa_arm(0.30, 0.50, 2.0) for name in (
                'fast_bge_centred_loo',
                'slow_gemma_score',
                'slow_qwen38_27b',
                'slow_qwen4_35b',
                'ensemble_2m_qwen38_gemma',
                'ensemble_3m',
                'two_layer_gemma_26b_oof',
                'two_layer_qwen38_27b_oof',
                'two_layer_qwen4_35b_oof',
                'two_layer_ensemble_2m_qwen38_gemma_oof',
                'two_layer_ensemble_3m_oof',
            )}
            if overrides:
                arms.update(overrides)
            diffs = {}
            for name in scaling.PRIMARY_PLACEMENT_ARMS:
                d_pr, d_r1 = (diff_overrides or {}).get(name, (-0.01, -0.01))
                diffs[f'{name}_minus_slow_gemma_score'] = {
                    'delta_pr_auc': {'ci_lo': d_pr},
                    'delta_recall_at_1ff': {'ci_lo': d_r1},
                }
            return {'arms': arms, 'paired_diffs_vs_gemma': diffs}

        def _pb_arm(bin_fpd: float, sev4_fpd: float, d_flag_lo: float, auc: float, auc_lo: float) -> dict:
            return {
                'b1_unperturbed': {
                    'unsupported_binary': {'flags_per_doc': {'mean': bin_fpd}},
                    'severity_ge_4': {'flags_per_doc': {'mean': sev4_fpd}},
                    'severity_eq_5': {'flags_per_doc': {'mean': 1.0}},
                },
                'b2_ablation': {
                    'delta_flag_rate': {'ci_lo': d_flag_lo},
                    'ablation_roc_auc': {'figure': auc, 'ci_lo': auc_lo},
                },
            }

        def _make_pb(overrides: dict[str, dict] | None = None, auc_diff_overrides: dict[str, float] | None = None) -> dict:
            arms = {name: _pb_arm(15.0, 12.0, -0.05, 0.55, 0.45) for name in (
                'gemma_26b', 'qwen38_27b', 'qwen4_35b', 'ensemble_2m_qwen38_gemma', 'ensemble_3m',
            )}
            if overrides:
                arms.update(overrides)
            diffs = {}
            for name in scaling.PRIMARY_PART_B_ARMS:
                d_auc_lo = (auc_diff_overrides or {}).get(name, -0.02)
                diffs[f'{name}_minus_gemma_26b'] = {'delta_ablation_roc_auc': {'ci_lo': d_auc_lo}}
            return {'arms': arms, 'paired_diffs_vs_gemma': diffs}

        # 1. Placement rescues G-05 bar; ablation verified; binary unsupported <= 10.0
        v1 = scaling.evaluate_verdicts(
            _make_pa({'ensemble_2m_qwen38_gemma': _pa_arm(0.74, 0.52, 0.85)}),
            _make_pb({'qwen38_27b': _pb_arm(8.5, 4.0, 0.10, 0.72, 0.60)}),
        )
        self.assertEqual(v1['slow_scaling_placement_verdict'], 'rescues_placement_to_g05_bar')
        self.assertEqual(v1['slow_scaling_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v1['slow_scaling_unsupported_verdict'], 'reduces_unsupported_to_actionable_bar')

        # 2. Placement improves over gemma below G-05 bar; ablation verified; severity>=4 <= 10.0
        v2 = scaling.evaluate_verdicts(
            _make_pa(diff_overrides={'two_layer_qwen38_27b_oof': (0.04, 0.03)}),
            _make_pb({'qwen4_35b': _pb_arm(13.0, 9.2, 0.05, 0.68, 0.56)}),
        )
        self.assertEqual(v2['slow_scaling_placement_verdict'], 'improves_over_gemma_below_g05_bar')
        self.assertEqual(v2['slow_scaling_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v2['slow_scaling_unsupported_verdict'], 'severity_gating_reduces_to_actionable_bar')

        # 3. Placement no gain; ablation improved over gemma but below bar -> unsupported unrescued
        v3 = scaling.evaluate_verdicts(
            _make_pa(diff_overrides={'slow_qwen38_27b': (0.04, -0.01)}),
            _make_pb(
                {'qwen38_27b': _pb_arm(4.0, 2.0, 0.05, 0.62, 0.52)},
                auc_diff_overrides={'qwen38_27b': 0.03},
            ),
        )
        self.assertEqual(v3['slow_scaling_placement_verdict'], 'no_gain_over_gemma_placement')
        self.assertEqual(v3['slow_scaling_ablation_verdict'], 'ablation_improved_below_bar')
        self.assertEqual(v3['slow_scaling_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # 4. All null / unrescued (even if volume is low when ablation fails)
        v4 = scaling.evaluate_verdicts(
            _make_pa(),
            _make_pb({'qwen38_27b': _pb_arm(3.0, 1.0, 0.0, 0.60, 0.50)}),
        )
        self.assertEqual(v4['slow_scaling_placement_verdict'], 'no_gain_over_gemma_placement')
        self.assertEqual(v4['slow_scaling_ablation_verdict'], 'ablation_signal_weak_or_null')
        self.assertEqual(v4['slow_scaling_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # 5. Ablation verified on one arm (high volume) + low volume on another unverified arm -> still unrescued!
        v5 = scaling.evaluate_verdicts(
            _make_pa(),
            _make_pb({
                'qwen38_27b': _pb_arm(14.0, 11.5, 0.12, 0.72, 0.60),
                'qwen4_35b': _pb_arm(3.0, 1.0, -0.02, 0.52, 0.44),
            }),
        )
        self.assertEqual(v5['slow_scaling_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v5['slow_scaling_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

    def test_per_arm_max_tokens_and_truncated_max_tokens_reporting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv96_fixture(Path(td), n_docs=10, sections_per_doc=2, paras_per_sec=2)
            scaling.freeze(
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                out=fx['mv96_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # 1. Verify qwen38_27b sends max_tokens=4096 and qwen4_35b sends max_tokens=16384,
            #    and that a finish_reason=='length' failure on a real item records 'truncated_max_tokens'.
            def _make_handler(truncate_first_real_item: bool):
                def _handler(call_n: int, body: dict):
                    # First 3 calls are synthetic smoke items -> succeed
                    if truncate_first_real_item and 4 <= call_n <= 3 + scaling.MAX_ATTEMPTS:
                        return 200, {
                            'choices': [{
                                'finish_reason': 'length',
                                'message': {'content': '<think>long reasoning cut off mid-thought'},
                            }],
                        }
                    user_msg = body['messages'][-1]['content']
                    if '<<<TARGET>>>' in user_msg:
                        return 200, {
                            'choices': [{
                                'finish_reason': 'stop',
                                'message': {'content': '{"misplaced": false, "score": 1, "better_paragraph": null}'},
                            }],
                        }
                    return 200, {
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {
                                'content': (
                                    '{"unsupported": false, "severity": 1, "reason_code": "supported_in_paragraph"}'
                                ),
                            },
                        }],
                    }
                return _handler

            for arm, expected_mt, trunc_real in (('qwen38_27b', 4096, False), ('qwen4_35b', 16384, True)):
                server, base_url, state = _start_fake_llm_server(_make_handler(trunc_real))
                try:
                    summary = scaling.verify(
                        model_arm=arm,
                        out=fx['mv96_out'],
                        mv94_dir=fx['mv94_dir'],
                        mv84_dir=fx['mv84_dir'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv93_results_path=fx['mv93_results_path'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url=base_url,
                        allow_loopback_test=True,
                        backoff_base=0.0,
                    )
                    self.assertEqual(summary['max_tokens'], expected_mt)
                    self.assertTrue(all(r['body']['max_tokens'] == expected_mt for r in state['requests']))
                    if trunc_real:
                        self.assertEqual(summary['items_failed'], 1)
                        rows = [
                            json.loads(line)
                            for line in (fx['mv96_out'] / f'part_a_{arm}.jsonl').read_text(encoding='utf-8').splitlines()
                        ]
                        err_rows = [r for r in rows if r['status'] == 'error']
                        self.assertEqual(len(err_rows), 1)
                        self.assertEqual(err_rows[0]['finish_reason'], 'length')
                        self.assertEqual(err_rows[0]['error'], 'truncated_max_tokens')
                finally:
                    server.shutdown()
                    server.server_close()

    def test_verify_model_env_guards_refuse_wrong_arm_and_cli_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv96_fixture(Path(td), n_docs=10, sections_per_doc=2, paras_per_sec=2)
            scaling.freeze(
                mv94_dir=fx['mv94_dir'],
                mv84_dir=fx['mv84_dir'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                out=fx['mv96_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            base_env = {k: v for k, v in os.environ.items() if k not in ('GQ_LEASE_ID', 'GQ_LEASE', 'GQ_MODEL')}

            # 1. --model bypass refused when GQ_MODEL is unset (even with active GQ_LEASE_ID)
            with mock.patch.dict(os.environ, {**base_env, 'GQ_LEASE_ID': 'lease-123'}, clear=True):
                with self.assertRaisesRegex(SystemExit, 'GQ_MODEL environment variable missing'):
                    scaling.verify(
                        model_arm='qwen38_27b',
                        out=fx['mv96_out'],
                        mv94_dir=fx['mv94_dir'],
                        mv84_dir=fx['mv84_dir'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv93_results_path=fx['mv93_results_path'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        model='c0.qwen3.8-27b-hq',
                        allow_loopback_test=False,
                    )

            # 2. Wrong-arm GQ_MODEL refused
            with mock.patch.dict(
                os.environ,
                {**base_env, 'GQ_LEASE_ID': 'lease-123', 'GQ_MODEL': 'c0.qwen4-35b-a3b-iq4'},
                clear=True,
            ):
                with self.assertRaisesRegex(SystemExit, 'does not match arm'):
                    scaling.verify(
                        model_arm='qwen38_27b',
                        out=fx['mv96_out'],
                        mv94_dir=fx['mv94_dir'],
                        mv84_dir=fx['mv84_dir'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv93_results_path=fx['mv93_results_path'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        allow_loopback_test=False,
                    )

            # 3. Mismatched --model vs GQ_MODEL refused
            with mock.patch.dict(
                os.environ,
                {**base_env, 'GQ_LEASE_ID': 'lease-123', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'},
                clear=True,
            ):
                with self.assertRaisesRegex(SystemExit, 'does not match GQ_MODEL'):
                    scaling.verify(
                        model_arm='qwen38_27b',
                        out=fx['mv96_out'],
                        mv94_dir=fx['mv94_dir'],
                        mv84_dir=fx['mv84_dir'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv93_results_path=fx['mv93_results_path'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        model='c2.qwen3.8-27b-hq',
                        allow_loopback_test=False,
                    )

    def test_d089_unload_command_syntax_and_missing_summary_fallback(self) -> None:
        host_python = '/work/embed-write/.venv/bin/python'
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            for arm in scaling.MODEL_ARMS:
                plain_claim = str(scaling.MODEL_ARM_SPECS[arm]['claim']).removeprefix('llm=')
                cmd = scaling.build_d089_unload_command(arm, out=out_dir)

                # Full command and inner bash -c script must both pass bash -n
                self.assertIn(host_python, cmd)
                res_full = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True)
                self.assertEqual(res_full.returncode, 0, msg=f'bash -n full failed: {res_full.stderr}')
                tokens = shlex.split(cmd)
                bash_idx = tokens.index('bash')
                self.assertEqual(tokens[bash_idx + 1], '-c')
                inner_script = tokens[bash_idx + 2]
                res_inner = subprocess.run(['bash', '-n', '-c', inner_script], capture_output=True, text=True)
                self.assertEqual(res_inner.returncode, 0, msg=f'bash -n inner failed: {res_inner.stderr}')

                # Prefix falls back cleanly to plain claim when verify_summary_<arm>.json is absent
                prefix_template = cmd.split(' && [ -n "$MODEL_ID" ]', 1)[0]
                self.assertNotIn(
                    host_python,
                    prefix_template.replace(host_python, '/ci/runner/python'),
                )
                prefix_only = (
                    prefix_template.replace(host_python, shlex.quote(sys.executable))
                    + ' && printf "%s" "$MODEL_ID"'
                )
                res_missing = subprocess.run(['bash', '-c', prefix_only], capture_output=True, text=True)
                self.assertEqual(res_missing.returncode, 0, msg=res_missing.stderr)
                self.assertEqual(res_missing.stdout, plain_claim)

                # Prefix uses verify_summary_<arm>.json['model'] when present
                summary_path = out_dir / f'verify_summary_{arm}.json'
                _write_json(summary_path, {'model': f'c2.{plain_claim}'})
                res_present = subprocess.run(['bash', '-c', prefix_only], capture_output=True, text=True)
                self.assertEqual(res_present.returncode, 0, msg=res_present.stderr)
                self.assertEqual(res_present.stdout, f'c2.{plain_claim}')


if __name__ == '__main__':
    unittest.main()
