"""Tests for MV-94 Step 1: D-112 Two-Layer Slow-Layer Local LLM Verifier Discovery."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import (
    _sha256_file,
    _write_json,
)
from tests.test_d112_5x_g05_operational_rescue import _build_synthetic_mv93_fixture


def _build_synthetic_mv94_fixture(
    root: Path,
    *,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    sents_per_para: int = 3,
    dim: int = 16,
    seed: int = 94901,
    corrupt_labels_for_blindness: bool = False,
    corrupt_upstream_results_for_blindness: bool = False,
    run_mv91_and_mv93_for_parity: bool = False,
) -> dict:
    """Build synthetic MV-84 + MV-90 + MV-91 + MV-93 + v3-units + v3-vectors fixture for MV-94 tests."""
    fx93 = _build_synthetic_mv93_fixture(
        root,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        sents_per_para=sents_per_para,
        dim=dim,
        seed=seed,
        corrupt_labels_for_blindness=corrupt_labels_for_blindness,
        corrupt_upstream_results_for_blindness=corrupt_upstream_results_for_blindness,
        run_mv91_for_parity=run_mv91_and_mv93_for_parity,
    )
    mv93_results = fx93['mv93_out'] / 'results.json'
    mv94_out = root / 'mv94-r313'
    record_path = root / 'mv94_prereg.json'

    if corrupt_upstream_results_for_blindness:
        mv93_results.parent.mkdir(parents=True, exist_ok=True)
        mv93_results.write_text('NOT_VALID_JSON_FORBIDDEN_IN_STEP1_MV93', encoding='utf-8')
    elif run_mv91_and_mv93_for_parity:
        rescue.freeze(
            mv84_dir=fx93['mv84_dir'],
            mv90_results_path=fx93['mv90_results_path'],
            mv91_results_path=fx93['mv91_results_path'],
            units_path=fx93['units_path'],
            vectors_dir=fx93['vectors_dir'],
            out=fx93['mv93_out'],
            record_path=fx93['record_path'],
            expected_sha256=fx93['expected_sha256'],
        )
        rescue.run(
            out=fx93['mv93_out'],
            mv84_dir=fx93['mv84_dir'],
            mv90_results_path=fx93['mv90_results_path'],
            mv91_results_path=fx93['mv91_results_path'],
            units_path=fx93['units_path'],
            vectors_dir=fx93['vectors_dir'],
            record_path=fx93['record_path'],
            expected_sha256=fx93['expected_sha256'],
            bootstrap_draws=20,
        )
    else:
        _write_json(mv93_results, {'row': 'MV-93', 'placeholder': True})

    expected_sha256 = {
        **fx93['expected_sha256'],
        'mv93': {'results.json': _sha256_file(mv93_results)},
    }
    return {
        **fx93,
        'mv93_results_path': mv93_results,
        'mv94_out': mv94_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
    }


def _start_fake_llm_server(handler_fn):
    """Start an ephemeral loopback OpenAI-compatible HTTP server for offline unit tests."""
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


class TestMV94TwoLayerSlowVerifier(unittest.TestCase):
    def test_step1_blindness_forbids_np_load_and_label_or_results_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv94_fixture(
                Path(td),
                corrupt_labels_for_blindness=True,
                corrupt_upstream_results_for_blindness=True,
            )
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = slow.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    out=fx['mv94_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = slow.verify_freeze(
                    out=fx['mv94_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv94_out'].iterdir()), ['freeze.json'])
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['predictions_npz_loaded'])
            self.assertFalse(frz['vectors_npy_loaded'])
            self.assertFalse(frz['labels_inspected'])
            self.assertFalse(frz['mv90_results_parsed'])
            self.assertFalse(frz['mv91_results_parsed'])
            self.assertFalse(frz['mv93_results_parsed'])
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(
                set(frz['upstream_sha256']),
                {'mv84', 'mv90', 'mv91', 'mv93', 'v3_units', 'v3_vectors'},
            )
            total_pinned = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_pinned, 13)
            self.assertEqual(frz['model_spec']['http_timeout_s'], 600.0)
            unload_cmd = frz['step2_commands']['d089_unload']
            self.assertNotIn('c0.gemma-26b', unload_cmd)
            self.assertIn('verify_summary.json', unload_cmd)
            self.assertIn('llm="$MODEL_ID"', unload_cmd)

    def test_extract_json_object_strips_think_block_with_braces(self) -> None:
        raw = (
            '<think>The schema is {"misplaced": bool, "score": 0..5}...</think>\n'
            '{"misplaced": false, "score": 1, "better_paragraph": null}'
        )
        obj, repaired = slow._extract_json_object(raw)
        self.assertEqual(obj, {'misplaced': False, 'score': 1, 'better_paragraph': None})
        self.assertTrue(repaired)

        clean_obj, clean_repaired = slow._extract_json_object(
            '{"misplaced": false, "score": 1, "better_paragraph": null}'
        )
        self.assertEqual(clean_obj, {'misplaced': False, 'score': 1, 'better_paragraph': None})
        self.assertFalse(clean_repaired)

    def test_part_a_funnel_blinding_and_cap_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv94_fixture(Path(td), n_docs=10, sections_per_doc=3, paras_per_sec=3)
            # Add isotropic noise to vectors so tau_r65 funnel includes both positives and negatives
            vec_path = fx['vectors_dir'] / 'vectors-sentence.npy'
            vecs = np.load(vec_path).astype(np.float32)
            rng_n = np.random.default_rng(12345)
            vecs = vecs + rng_n.normal(0.0, 2.5, size=vecs.shape).astype(np.float32)
            np.save(vec_path, vecs)
            vec_meta_path = fx['vectors_dir'] / 'vectors-sentence.json'
            vec_meta = json.loads(vec_meta_path.read_text(encoding='utf-8'))
            vec_meta['vectors_sha256'] = _sha256_file(vec_path)
            _write_json(vec_meta_path, vec_meta)
            fx['expected_sha256']['v3_vectors'] = {
                'vectors-sentence.npy': vec_meta['vectors_sha256'],
                'vectors-sentence.json': _sha256_file(vec_meta_path),
            }
            slow.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv94_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            manifest = slow.build_funnel(
                out=fx['mv94_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            pa = manifest['part_a']
            self.assertEqual(pa['perturb_seed'], slow.PART_A_PERTURB_SEED)
            self.assertEqual(pa['insert_seed'], slow.PART_A_INSERT_SEED)
            self.assertEqual(pa['funnel_recall_target_used'], slow.PART_A_PRIMARY_RECALL_TARGET)
            self.assertFalse(pa['fallback_triggered'])
            self.assertGreater(len(pa['funnel_items']), 0)

            pos_items = [it for it in pa['funnel_items'] if it['y'] == 1]
            neg_items = [it for it in pa['funnel_items'] if it['y'] == 0]
            self.assertGreater(len(pos_items), 0)
            self.assertGreater(len(neg_items), 0)

            forbidden_tokens = (
                'perturbed', 'unperturbed', 'planted', 'bge_centred_loo',
                'fast_score', 'tau_r65', 'tau_r60', 'true_home', 'label=', 'y=1', 'y=0',
            )
            for it in pa['funnel_items']:
                prompt = slow.format_part_a_prompt(it)
                self.assertIn('<<<TARGET>>>', prompt)
                self.assertIn('<<</TARGET>>>', prompt)
                self.assertIn('P1:', prompt)
                self.assertIn(f'P{it["n_paragraphs"]}:', prompt)
                low = prompt.lower()
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, low, f'blinding leak {tok!r} in Part A prompt')
                self.assertLessEqual(len(prompt), slow.PROMPT_MAX_CHARS)

            # Force cap fallback to tau_r60
            manifest_fb = slow.build_funnel(
                out=fx['mv94_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                funnel_max_items=5,
            )
            self.assertTrue(manifest_fb['part_a']['fallback_triggered'])
            self.assertEqual(manifest_fb['part_a']['funnel_recall_target_used'], slow.PART_A_FALLBACK_RECALL_TARGET)

    def test_part_b_c5_high_conf_and_ablation_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv94_fixture(Path(td), n_docs=10, sections_per_doc=3, paras_per_sec=3)
            # Adjust MV-84 predictions.npz so we deterministically have BOTH C5_high_conf paragraphs
            # AND grounded paragraphs (high-conf finding + cites_source/quantified sentence)
            npz_path = fx['mv84_dir'] / 'predictions.npz'
            with np.load(npz_path) as data:
                arrays = {k: np.array(data[k], copy=True) for k in data.files}
            # In sections_compat, each section has 3 paras x 3 sents = 9 sents.
            # Set para 0 (sents 0,1,2): all high-conf finding, uncited, unhedged, unquantified -> C5_high_conf
            # Set para 1 (sents 3,4,5): sent 3,4 high-conf finding (uncited, unhedged, unquantified);
            #                           sent 5 cites_source=0.92, quantified=0.90 -> grounded ablation candidate!
            # Set para 2 (sents 6,7,8): describe_method_or_procedure -> method-grounded (not ablation candidate)
            role_idx_finding = 5  # report_finding_or_observation
            role_idx_method = 4   # describe_method_or_procedure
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
            fx['expected_sha256']['mv84']['predictions.npz'] = _sha256_file(npz_path)

            slow.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv94_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            manifest = slow.build_funnel(
                out=fx['mv94_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            pb = manifest['part_b']
            # 10 docs x 3 secs x 1 para0 = 30 C5_high_conf paragraphs
            self.assertEqual(len(pb['b1_items']), 30)
            # 10 docs x 3 secs x 1 para1 = 30 grounded ablation pairs (<= 5/doc, <= 120 total)
            self.assertEqual(pb['n_ablation_pairs'], 30)
            self.assertEqual(len(pb['b2_items']), 60)

            by_pair: dict[str, dict[str, dict]] = {}
            forbidden_tokens = ('intact', 'ablated', 'c5_high_conf', 'positive_control', 'ablation')
            for it in pb['b1_items'] + pb['b2_items']:
                prompt = slow.format_part_b_prompt(it)
                self.assertIn('<<<TARGET_PARAGRAPH>>>', prompt)
                self.assertIn('<<</TARGET_PARAGRAPH>>>', prompt)
                low = prompt.lower()
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, low, f'blinding leak {tok!r} in Part B prompt')
                if it['subtask'] == 'b2':
                    by_pair.setdefault(it['pair_id'], {})[it['condition']] = it

            for pair_id, pair in by_pair.items():
                self.assertEqual(set(pair), {'intact', 'ablated'})
                intact = pair['intact']
                ablated = pair['ablated']
                # Same target paragraph index, same surrounding paragraphs
                self.assertEqual(intact['target_para_idx'], ablated['target_para_idx'])
                t_idx = intact['target_para_idx']
                for i, (p_i, p_a) in enumerate(zip(intact['paragraphs'], ablated['paragraphs'])):
                    if i == t_idx:
                        self.assertEqual(len(p_i), 3)
                        self.assertEqual(len(p_a), 2)
                        self.assertEqual(p_a, p_i[:2])
                    else:
                        self.assertEqual(p_i, p_a)

    def test_verify_loopback_llm_lease_guard_smoke_schema_retry_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv94_fixture(Path(td), n_docs=10, sections_per_doc=2, paras_per_sec=2)
            slow.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv94_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            slow.build_funnel(
                out=fx['mv94_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                funnel_max_items=4,
            )

            # 1. Fail-closed without active gq lease / GQ_MODEL when allow_loopback_test=False
            clean_env = {k: v for k, v in os.environ.items() if k not in ('GQ_LEASE_ID', 'GQ_LEASE', 'GQ_MODEL')}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with self.assertRaises(SystemExit):
                    slow.verify(
                        out=fx['mv94_out'],
                        mv84_dir=fx['mv84_dir'],
                        mv90_results_path=fx['mv90_results_path'],
                        mv91_results_path=fx['mv91_results_path'],
                        mv93_results_path=fx['mv93_results_path'],
                        units_path=fx['units_path'],
                        vectors_dir=fx['vectors_dir'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        allow_loopback_test=False,
                    )

            # 2. Prompt-length cap guard (> 32,000 chars)
            with self.assertRaises(SystemExit):
                slow._assert_prompt_within_cap('sys', 'x' * (slow.PROMPT_MAX_CHARS + 1))

            # 3. Fake loopback server testing:
            #    - HTTP 400 on response_format (triggers schema fallback)
            #    - First real Part A item returns invalid better_paragraph=999 then valid fenced JSON (retry + parse repair)
            #    - Valid Part A and Part B JSON responses for all other items
            seen_first_real_a = {'done': False}

            def _handler(call_n: int, body: dict):
                if 'response_format' in body:
                    return 400, {'error': {'message': 'json_schema unsupported'}}
                user_msg = body['messages'][-1]['content']
                is_part_a = '<<<TARGET>>>' in user_msg
                if call_n <= 6:
                    # Smoke calls (3 items; with 400 fallback each takes 2 requests initially until fallback sticky)
                    if is_part_a:
                        return 200, {
                            'choices': [{
                                'finish_reason': 'stop',
                                'message': {'content': '{"misplaced": true, "score": 5, "better_paragraph": 1}'},
                            }],
                        }
                    return 200, {
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {
                                'content': (
                                    '{"unsupported": true, "severity": 4, '
                                    '"reason_code": "empirical_claim_no_citation_or_data"}'
                                ),
                            },
                        }],
                    }
                if is_part_a:
                    if not seen_first_real_a['done']:
                        seen_first_real_a['done'] = True
                        return 200, {
                            'choices': [{
                                'finish_reason': 'stop',
                                'message': {'content': '{"misplaced": true, "score": 4, "better_paragraph": 999}'},
                            }],
                        }
                    return 200, {
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {'content': '```json\n{"misplaced": false, "score": 1, "better_paragraph": null}\n```'},
                        }],
                    }
                return 200, {
                    'choices': [{
                        'finish_reason': 'stop',
                        'message': {
                            'content': '{"unsupported": false, "severity": 1, "reason_code": "supported_in_paragraph"}',
                        },
                    }],
                }

            server, base_url, state = _start_fake_llm_server(_handler)
            try:
                summary1 = slow.verify(
                    out=fx['mv94_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=base_url,
                    model='c0.gemma-26b',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertTrue(summary1['smoke_ok'])
                self.assertGreaterEqual(summary1['schema_fallbacks'], 1)
                self.assertGreaterEqual(summary1['parse_repairs'], 1)
                self.assertEqual(summary1['items_failed'], 0)
                n_reqs_first = len(state['requests'])
                self.assertGreater(n_reqs_first, 3)

                # Re-running verify must skip all already-completed items with 0 duplicate requests!
                summary2 = slow.verify(
                    out=fx['mv94_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=base_url,
                    model='c0.gemma-26b',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(state['requests']), n_reqs_first)
                self.assertEqual(summary2['requests_sent'], 0)
                self.assertGreater(summary2['items_skipped_resume'], 0)
            finally:
                server.shutdown()
                server.server_close()

    def test_evaluate_parity_oof_logistic_bootstrap_and_part_b_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv94_fixture(
                Path(td),
                n_docs=10,
                sections_per_doc=3,
                paras_per_sec=3,
                run_mv91_and_mv93_for_parity=True,
            )
            slow.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv94_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            manifest = slow.build_funnel(
                out=fx['mv94_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # Write synthetic Part A and Part B journals directly (simulating Step 2 verify completion)
            pa_rows = []
            for it in manifest['part_a']['funnel_items']:
                is_pos = it['y'] == 1
                pa_rows.append({
                    'item_id': it['item_id'],
                    'part': 'A',
                    'status': 'ok',
                    'parsed': {
                        'misplaced': bool(is_pos),
                        'score': 5 if is_pos else 1,
                        'better_paragraph': it['true_home_paragraph'] if is_pos else None,
                    },
                    'attempts': 1,
                    'schema_fallback': False,
                    'parse_repaired': False,
                    'model': 'c0.gemma-26b',
                    'lease_id': 'test-lease',
                })
            with (fx['mv94_out'] / 'part_a_journal.jsonl').open('w', encoding='utf-8') as jf:
                for row in pa_rows:
                    jf.write(json.dumps(row) + '\n')

            pb_rows = []
            for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']:
                is_abl = it.get('condition') == 'ablated'
                pb_rows.append({
                    'item_id': it['item_id'],
                    'part': 'B',
                    'status': 'ok',
                    'parsed': {
                        'unsupported': bool(is_abl),
                        'severity': 5 if is_abl else 1,
                        'reason_code': (
                            'empirical_claim_no_citation_or_data' if is_abl else 'supported_in_paragraph'
                        ),
                    },
                    'attempts': 1,
                    'schema_fallback': False,
                    'parse_repaired': False,
                    'model': 'c0.gemma-26b',
                    'lease_id': 'test-lease',
                })
            with (fx['mv94_out'] / 'part_b_journal.jsonl').open('w', encoding='utf-8') as jf:
                for row in pb_rows:
                    jf.write(json.dumps(row) + '\n')

            res = slow.evaluate(
                out=fx['mv94_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertLessEqual(res['parity_check']['max_abs_diff'], slow.PARITY_ATOL)
            pa = res['part_a_placement']
            self.assertIn('fast_bge_centred_loo', pa['arms'])
            self.assertIn('slow_gemma_score', pa['arms'])
            self.assertIn('two_layer_oof', pa['arms'])
            self.assertEqual(pa['target_paragraph_hit_rate']['detected_positives']['rate'], 1.0)
            for k in range(slow.N_FOLDS):
                self.assertTrue(pa['two_layer_oof_folds'][str(k)]['converged'])
                self.assertLessEqual(pa['two_layer_oof_folds'][str(k)]['grad_norm'], slow.LOGISTIC_GTOL)

            pb = res['part_b_unsupported']
            self.assertIn('unsupported_binary', pb['b1_unperturbed'])
            self.assertIn('severity_ge_4', pb['b1_unperturbed'])
            self.assertIn('severity_eq_5', pb['b1_unperturbed'])
            self.assertIn('ablation_roc_auc', pb['b2_ablation'])
            self.assertIn('delta_flag_rate', pb['b2_ablation'])
            self.assertIn('paired_flip_rate', pb['b2_ablation'])
            self.assertIn('two_layer_placement_verdict', res['verdicts'])
            self.assertIn('ablation_sensitivity_verdict', res['verdicts'])
            self.assertIn('two_layer_unsupported_volume_verdict', res['verdicts'])

    def test_evaluate_verdicts_all_branches(self) -> None:
        def _arm(p50: float, r50: float, ff50: float) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _pa(slow_arm: dict, two_arm: dict, d_pr_lo: float, d_r1_lo: float) -> dict:
            return {
                'arms': {
                    'fast_bge_centred_loo': _arm(0.20, 0.50, 2.0),
                    'slow_gemma_score': slow_arm,
                    'two_layer_oof': two_arm,
                },
                'paired_diffs_vs_fast': {
                    'two_layer_oof_minus_fast_bge_centred_loo': {
                        'delta_pr_auc': {'ci_lo': d_pr_lo},
                        'delta_recall_at_1ff': {'ci_lo': d_r1_lo},
                    },
                },
            }

        def _pb(bin_fpd: float, sev4_fpd: float, d_flag_lo: float, auc: float, auc_lo: float) -> dict:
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

        # Part A branch 1a: slow_gemma_score clears G-05 bar
        v1a = slow.evaluate_verdicts(
            _pa(_arm(0.75, 0.55, 0.8), _arm(0.40, 0.50, 1.5), -0.01, -0.01),
            _pb(8.0, 4.0, 0.10, 0.75, 0.62),
        )
        self.assertEqual(v1a['two_layer_placement_verdict'], 'two_layer_rescues_placement_to_g05_bar')
        self.assertEqual(v1a['ablation_sensitivity_verdict'], 'ablation_signal_verified')
        self.assertEqual(v1a['two_layer_unsupported_volume_verdict'], 'slow_layer_reduces_unsupported_to_actionable_bar')

        # Part A branch 1b: two_layer_oof clears G-05 bar; Part B severity_ge_4 clears bar
        v1b = slow.evaluate_verdicts(
            _pa(_arm(0.50, 0.50, 1.5), _arm(0.72, 0.51, 0.95), 0.05, 0.05),
            _pb(12.5, 9.5, 0.05, 0.68, 0.56),
        )
        self.assertEqual(v1b['two_layer_placement_verdict'], 'two_layer_rescues_placement_to_g05_bar')
        self.assertEqual(v1b['ablation_sensitivity_verdict'], 'ablation_signal_verified')
        self.assertEqual(
            v1b['two_layer_unsupported_volume_verdict'],
            'slow_layer_severity_gating_reduces_to_actionable_bar',
        )

        # Part A branch 2: improves below G-05 bar; Part B volume > 10 even at severity >= 4
        v2 = slow.evaluate_verdicts(
            _pa(_arm(0.45, 0.50, 1.8), _arm(0.55, 0.50, 1.4), 0.03, 0.02),
            _pb(14.0, 11.0, 0.05, 0.70, 0.58),
        )
        self.assertEqual(v2['two_layer_placement_verdict'], 'two_layer_improves_placement_below_g05_bar')
        self.assertEqual(v2['ablation_sensitivity_verdict'], 'ablation_signal_verified')
        self.assertEqual(
            v2['two_layer_unsupported_volume_verdict'],
            'slow_layer_unsupported_unrescued_or_insensitive',
        )

        # Part A branch 3: fails to rescue; Part B weak ablation blocks actionable verdict even with low volume!
        v3 = slow.evaluate_verdicts(
            _pa(_arm(0.30, 0.50, 2.0), _arm(0.35, 0.50, 1.9), 0.03, -0.01),
            _pb(3.0, 1.0, 0.0, 0.70, 0.58),
        )
        self.assertEqual(v3['two_layer_placement_verdict'], 'slow_layer_fails_to_rescue_placement')
        self.assertEqual(v3['ablation_sensitivity_verdict'], 'ablation_signal_weak_or_null')
        self.assertEqual(
            v3['two_layer_unsupported_volume_verdict'],
            'slow_layer_unsupported_unrescued_or_insensitive',
        )

        # Part B ablation_roc_auc < 0.65 or ci_lo <= 0.55 -> weak_or_null
        v4 = slow.evaluate_verdicts(
            _pa(_arm(0.30, 0.50, 2.0), _arm(0.35, 0.50, 1.9), -0.01, -0.01),
            _pb(5.0, 2.0, 0.15, 0.64, 0.58),
        )
        self.assertEqual(v4['ablation_sensitivity_verdict'], 'ablation_signal_weak_or_null')
        v5 = slow.evaluate_verdicts(
            _pa(_arm(0.30, 0.50, 2.0), _arm(0.35, 0.50, 1.9), -0.01, -0.01),
            _pb(5.0, 2.0, 0.15, 0.68, 0.55),
        )
        self.assertEqual(v5['ablation_sensitivity_verdict'], 'ablation_signal_weak_or_null')

    def test_fail_closed_on_mutated_hashes_and_extra_step1_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv94_fixture(Path(td))
            slow.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv91_results_path=fx['mv91_results_path'],
                mv93_results_path=fx['mv93_results_path'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['mv94_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # Extra file in Step 1 out dir -> verify_freeze fails closed
            stray = fx['mv94_out'] / 'stray.txt'
            stray.write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                slow.verify_freeze(
                    out=fx['mv94_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            stray.unlink()

            # Mutated mv93/results.json -> verify_freeze, build_funnel, verify, evaluate all fail closed
            fx['mv93_results_path'].write_text('{"mutated": true}', encoding='utf-8')
            for fn in (slow.verify_freeze, slow.build_funnel, slow.verify, slow.evaluate):
                kwargs = dict(
                    out=fx['mv94_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv91_results_path=fx['mv91_results_path'],
                    mv93_results_path=fx['mv93_results_path'],
                    units_path=fx['units_path'],
                    vectors_dir=fx['vectors_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                if fn is slow.verify:
                    kwargs['allow_loopback_test'] = True
                    kwargs['base_url'] = 'http://127.0.0.1:9999'
                with self.assertRaises(SystemExit):
                    fn(**kwargs)


if __name__ == '__main__':
    unittest.main()
