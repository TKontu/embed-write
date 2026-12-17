"""Tests for MV-110 Step 1: D-112 G-07.2 Two-Layer Evidence-Prior Support Retrieval Rescue."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

from experiments import d112_g07_evprior_rerank_rescue as mv110
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_g07_support_retrieval_and_cross_para import (
    _build_synthetic_mv104_fixture,
    _write_jsonl,
)


def _build_synthetic_mv110_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 2,
    paras_per_sec: int = 3,
    dim: int = 16,
    seed: int = 110901,
) -> dict:
    """Build synthetic upstream fixture (17 pinned files: mv84+mv90+mv92+mv94+mv104) for MV-110 tests."""
    mv110_out = root / 'mv110-r313'
    record_path = root / 'mv110_prereg.json'

    if opaque_bytes_for_blindness:
        fx104 = _build_synthetic_mv104_fixture(root, opaque_bytes_for_blindness=True)
        mv104_dir = fx104['mv104_out']
        mv104_dir.mkdir(parents=True, exist_ok=True)
        mv104_hashes: dict[str, str] = {}
        for name in mv110.MV104_PINNED_FILES:
            p = mv104_dir / name
            p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_mv104_' + name.encode('utf-8'))
            mv104_hashes[name] = _sha256_file(p)
        expected_sha256 = {
            **fx104['expected_sha256'],
            'mv104': mv104_hashes,
        }
        return {
            'mv84_dir': fx104['mv84_dir'],
            'mv90_results_path': fx104['mv90_results_path'],
            'mv92_dir': fx104['mv92_dir'],
            'mv94_dir': fx104['mv94_dir'],
            'mv104_dir': mv104_dir,
            'mv110_out': mv110_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build full synthetic MV-104 upstream (including mv104 freeze, candidates_manifest, results)
    fx104 = _build_synthetic_mv104_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        dim=dim,
        seed=seed,
    )
    mv104.freeze(
        mv84_dir=fx104['mv84_dir'],
        mv90_results_path=fx104['mv90_results_path'],
        mv92_dir=fx104['mv92_dir'],
        mv94_dir=fx104['mv94_dir'],
        out=fx104['mv104_out'],
        record_path=fx104['record_path'],
        expected_sha256=fx104['expected_sha256'],
    )
    man104 = mv104.build_candidates(
        out=fx104['mv104_out'],
        mv84_dir=fx104['mv84_dir'],
        mv90_results_path=fx104['mv90_results_path'],
        mv92_dir=fx104['mv92_dir'],
        mv94_dir=fx104['mv94_dir'],
        record_path=fx104['record_path'],
        expected_sha256=fx104['expected_sha256'],
    )
    for arm in mv104.MODEL_ARMS:
        pa_rows = []
        for q in man104['part_a']['queries']:
            pos_set = set(q['pos_eval_idxs'])
            scores = {
                str(i): (9 if c['eval_idx'] in pos_set else 2)
                for i, c in enumerate(q['rerank_candidates'], start=1)
            }
            ranked = [i for i, c in enumerate(q['rerank_candidates'], start=1) if c['eval_idx'] in pos_set][:5]
            pa_rows.append({
                'item_id': q['query_id'],
                'part': 'A',
                'model_arm': arm,
                'status': 'ok',
                'parsed': {'ranked_ids': ranked, 'support_scores': scores},
            })
        _write_jsonl(fx104['mv104_out'] / f'part_a_{arm}.jsonl', pa_rows)
        pb_rows = []
        for it in man104['part_b']['items']:
            is_b1 = it['condition'] == 'unperturbed_c5_high_conf'
            pb_rows.append({
                'item_id': it['item_id'],
                'part': 'B',
                'model_arm': arm,
                'status': 'ok',
                'parsed': {
                    'makes_substantive_claim': True,
                    'cross_para_supported': is_b1,
                    'best_support_score': 8 if is_b1 else 2,
                    'supporting_candidate_ids': [1] if is_b1 else [],
                    'unsupported': not is_b1,
                    'reason_code': 'supported_cross_paragraph' if is_b1 else 'unsupported_even_with_context',
                },
            })
        _write_jsonl(fx104['mv104_out'] / f'part_b_{arm}.jsonl', pb_rows)
    res104 = mv104.evaluate(
        out=fx104['mv104_out'],
        mv84_dir=fx104['mv84_dir'],
        mv90_results_path=fx104['mv90_results_path'],
        mv92_dir=fx104['mv92_dir'],
        mv94_dir=fx104['mv94_dir'],
        record_path=fx104['record_path'],
        expected_sha256=fx104['expected_sha256'],
        bootstrap_draws=10,
    )
    mv104_dir = fx104['mv104_out']
    expected_sha256 = {
        **fx104['expected_sha256'],
        'mv104': {f: _sha256_file(mv104_dir / f) for f in mv110.MV104_PINNED_FILES},
    }
    return {
        'mv84_dir': fx104['mv84_dir'],
        'mv90_results_path': fx104['mv90_results_path'],
        'mv92_dir': fx104['mv92_dir'],
        'mv94_dir': fx104['mv94_dir'],
        'mv104_dir': mv104_dir,
        'mv110_out': mv110_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'all_docs': fx104['all_docs'],
        'man104': man104,
        'res104': res104,
    }


class TestMV110EvpriorRerankRescue(unittest.TestCase):
    def test_step1_blindness_hashes_17_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv110_fixture(root, opaque_bytes_for_blindness=True)

            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv110.freeze(
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    out=fx['mv110_out'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
                ver = mv110.verify_freeze(
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

            self.assertEqual(frz['row'], 'MV-110')
            self.assertEqual(frz['gate'], 'd112_g07_evprior_rerank_rescue')
            self.assertFalse(frz['step2_run'])
            self.assertFalse(frz['upstream_json_parsed'])
            self.assertFalse(frz['np_load_called'])
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertTrue(ver['ok'])
            self.assertEqual(sorted(p.name for p in fx['mv110_out'].iterdir()), ['freeze.json'])
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 17)

            # Extra file refusal in Step 1 out dir
            extra = fx['mv110_out'] / 'unexpected.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv110.verify_freeze(
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )
            extra.unlink()

            # Upstream tamper refusal (mv104 results.json)
            (fx['mv104_dir'] / 'results.json').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mv110.verify_freeze(
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_build_candidates_evprior_top20_parity_and_deterministic_shuffle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv110_fixture(root, n_docs=8, sections_per_doc=2, paras_per_sec=3)
            mv110.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                out=fx['mv110_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man1 = mv110.build_candidates(
                out=fx['mv110_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man2 = mv110.build_candidates(
                out=fx['mv110_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            self.assertEqual(man1, man2)
            self.assertEqual(man1['n_all_eligible'], fx['man104']['part_a']['n_all_eligible'])
            self.assertEqual(man1['n_mv94_b2_slice'], fx['man104']['part_a']['n_mv94_b2_slice'])
            self.assertLessEqual(man1['mv104_parity']['max_abs_diff'], mv110.PARITY_ATOL)

            any_shuffled_diff = False
            for q in man1['queries']:
                rem_set = set(q['remaining_eval_idxs'])
                pos_set = set(q['pos_eval_idxs'])
                pool_set = set(q['candidate_eval_idxs'])
                self.assertTrue(pos_set.issubset(pool_set))
                self.assertTrue(rem_set.isdisjoint(pool_set))
                top_stage1 = q['stage1_top_k_eval_idxs']
                self.assertLessEqual(len(top_stage1), mv110.TOP_K_RERANK)
                self.assertEqual(len(top_stage1), min(mv110.TOP_K_RERANK, len(pool_set)))
                presented = [c['eval_idx'] for c in q['rerank_candidates']]
                self.assertEqual(sorted(top_stage1), sorted(presented))
                if len(presented) >= 3 and presented != top_stage1:
                    any_shuffled_diff = True
            self.assertTrue(any_shuffled_diff)

            # Fail-closed on MV-104 results parity mismatch
            bad_res = json.loads((fx['mv104_dir'] / 'results.json').read_text(encoding='utf-8'))
            bad_res['part_a']['all_eligible']['arms']['hybrid_bge_bm25_evprior_oof']['recall_at_5']['figure'] = 0.123456
            _write_json(fx['mv104_dir'] / 'results.json', bad_res)
            fx['expected_sha256']['mv104']['results.json'] = _sha256_file(fx['mv104_dir'] / 'results.json')
            # Refreeze with tampered results.json so verify_freeze passes and parity check catches it
            (fx['mv110_out'] / 'candidates_manifest.json').unlink()
            mv110.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                out=fx['mv110_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            with self.assertRaises(SystemExit):
                mv110.build_candidates(
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                )

    def test_rerank_response_validator_think_stripping_and_borda_tiebreak(self) -> None:
        valid = {
            'ranked_candidate_ids': [2, 1],
            'support_scores': {'1': 6, '2': 9, '3': 0},
            'reason_code': 'direct_support_found',
        }
        self.assertEqual(mv110.validate_rerank_response(valid, 3), valid)
        # Fail-closed rejections: bool, duplicate, out-of-range, missing key, bad reason_code
        self.assertIsNone(mv110.validate_rerank_response({**valid, 'ranked_candidate_ids': [True]}, 3))
        self.assertIsNone(mv110.validate_rerank_response({**valid, 'ranked_candidate_ids': [1, 1]}, 3))
        self.assertIsNone(mv110.validate_rerank_response({**valid, 'ranked_candidate_ids': [4]}, 3))
        self.assertIsNone(mv110.validate_rerank_response({**valid, 'support_scores': {'1': 6, '2': 11, '3': 0}}, 3))
        self.assertIsNone(mv110.validate_rerank_response({**valid, 'support_scores': {'1': 6, '2': 9}}, 3))
        self.assertIsNone(mv110.validate_rerank_response({**valid, 'reason_code': 'invented'}, 3))

        raw = '<think>internal chain of thought</think>\n```json\n' + json.dumps(valid) + '\n```'
        obj, repaired = mv110._extract_json_object(raw)
        self.assertTrue(repaired)
        self.assertEqual(mv110.validate_rerank_response(obj, 3), valid)

        # Deterministic tie-breaking by Stage-1 OOF score for unranked/tied candidates
        cands = [
            {'eval_idx': 10, 'stage1_oof_score': 0.20},
            {'eval_idx': 20, 'stage1_oof_score': 0.85},
            {'eval_idx': 30, 'stage1_oof_score': 0.50},
        ]
        tied_resp = {
            'ranked_candidate_ids': [],
            'support_scores': {'1': 5, '2': 5, '3': 5},
            'reason_code': 'partial_support_only',
        }
        ranked = mv110._rank_single_model_candidates(cands, tied_resp)
        self.assertEqual(ranked, [20, 30, 10])

        # 2-model Borda tie-break by Stage-1 OOF score
        r_m1 = [10, 20, 30]  # Borda: 10->2, 20->1, 30->0
        r_m2 = [20, 10, 30]  # Borda: 20->2, 10->1, 30->0 => 10 and 20 tied at 3
        stage1_map = {10: 0.20, 20: 0.85, 30: 0.50}
        borda_ranked = mv110._rank_borda_2m(r_m1, r_m2, stage1_map)
        self.assertEqual(borda_ranked, [20, 10, 30])

    def test_verify_loopback_guards_smoke_resume_and_d089_unload(self) -> None:
        # D-089 unload syntax & placement-safe ->c0./->c2. regex check
        for arm in mv110.MODEL_ARMS:
            cmd = mv110.build_d089_unload_command(arm, out=Path('/tmp/mv110-test'))
            self.assertIn('->c[02]\\.', cmd)
            res = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv110_fixture(root, n_docs=5, sections_per_doc=2, paras_per_sec=3)
            mv110.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                out=fx['mv110_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            mv110.build_candidates(
                out=fx['mv110_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )

            # $GQ_MODEL vs model_arm guard refusal
            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease123', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'}, clear=False):
                with self.assertRaises(SystemExit):
                    mv110.verify(
                        model_arm='qwen4_35b',
                        out=fx['mv110_out'],
                        mv84_dir=fx['mv84_dir'],
                        mv90_results_path=fx['mv90_results_path'],
                        mv92_dir=fx['mv92_dir'],
                        mv94_dir=fx['mv94_dir'],
                        mv104_dir=fx['mv104_dir'],
                        record_path=fx['record_path'],
                        expected_sha256=fx['expected_sha256'],
                        base_url='http://127.0.0.1:9999',
                        allow_loopback_test=False,
                    )

            seen_prompts: list[str] = []
            trunc_once = {'done': False}

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_POST(self) -> None:
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(length).decode('utf-8'))
                    usr = body['messages'][-1]['content']
                    seen_prompts.append(usr)
                    k = 0
                    while f'[{k + 1}] ' in usr:
                        k += 1
                    if not trunc_once['done'] and len(seen_prompts) > 2:
                        trunc_once['done'] = True
                        payload = {
                            'choices': [{'message': {'content': '<think>truncated...'}, 'finish_reason': 'length'}],
                        }
                    else:
                        scores = {str(i): (9 if i == 1 else 2) for i in range(1, k + 1)}
                        resp_obj = {
                            'ranked_candidate_ids': [1],
                            'support_scores': scores,
                            'reason_code': 'direct_support_found',
                        }
                        payload = {
                            'choices': [{'message': {'content': '<think>ok</think>' + json.dumps(resp_obj)}, 'finish_reason': 'stop'}],
                        }
                    raw = json.dumps(payload).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                url = f'http://127.0.0.1:{port}'
                s1 = mv110.verify(
                    model_arm='qwen4_35b',
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertTrue(s1['smoke_ok'])
                self.assertEqual(s1['counters']['items_failed'], 0)
                self.assertGreaterEqual(s1['counters']['truncated_max_tokens'], 1)
                self.assertIn('synthetic', seen_prompts[0].lower())
                self.assertIn('synthetic', seen_prompts[1].lower())

                # Resume test: second run sends 0 requests
                n_before = len(seen_prompts)
                s2 = mv110.verify(
                    model_arm='qwen4_35b',
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(seen_prompts), n_before)
                self.assertEqual(s2['counters']['requests_sent'], 0)
                self.assertGreater(s2['counters']['items_skipped_resume'], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_end_to_end_synthetic_evaluate_7_arms_and_parity_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _build_synthetic_mv110_fixture(root, n_docs=6, sections_per_doc=2, paras_per_sec=3)
            mv110.freeze(
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                out=fx['mv110_out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            man = mv110.build_candidates(
                out=fx['mv110_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            for arm in mv110.MODEL_ARMS:
                rows = []
                for q in man['queries']:
                    pos_set = set(q['pos_eval_idxs'])
                    scores = {}
                    ranked = []
                    for i, c in enumerate(q['rerank_candidates'], start=1):
                        is_p = c['eval_idx'] in pos_set
                        scores[str(i)] = 9 if is_p else 2
                        if is_p:
                            ranked.append(i)
                    rows.append({
                        'item_id': q['query_id'],
                        'model_arm': arm,
                        'status': 'ok',
                        'parsed': {
                            'ranked_candidate_ids': ranked[:5],
                            'support_scores': scores,
                            'reason_code': 'direct_support_found' if ranked else 'no_direct_support_in_candidates',
                        },
                    })
                _write_jsonl(fx['mv110_out'] / f'rerank_{arm}.jsonl', rows)

            res = mv110.evaluate(
                out=fx['mv110_out'],
                mv84_dir=fx['mv84_dir'],
                mv90_results_path=fx['mv90_results_path'],
                mv92_dir=fx['mv92_dir'],
                mv94_dir=fx['mv94_dir'],
                mv104_dir=fx['mv104_dir'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
                bootstrap_draws=20,
            )
            self.assertEqual(res['row'], 'MV-110')
            self.assertEqual(len(mv110.ALL_ARMS), 7)
            for slice_key in ('all_eligible', 'mv94_b2_74_slice'):
                sl = res['slices'][slice_key]
                for arm in mv110.ALL_ARMS:
                    self.assertIn(arm, sl['arms'])
                    for mk in (
                        'recall_at_5',
                        'hit_at_5',
                        'recall_at_1',
                        'recall_at_20',
                        'mrr',
                        'ndcg_at_5',
                        'same_section_hit_share',
                    ):
                        self.assertIn(mk, sl['arms'][arm])
                for r_arm in mv110.RESCUE_ARMS:
                    self.assertIn(f'{r_arm}_minus_mv104_evprior_oof', sl['deltas'])
                self.assertIn('two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen', sl['deltas'])

            self.assertIn('g07_2_rescue_bar_verdict', res['verdicts'])
            self.assertIn('g07_2_two_layer_vs_rerank_only_verdict', res['verdicts'])
            self.assertIn('g07_2_b2_slice_bar_verdict', res['verdicts'])

            # Parity refusal when candidates_manifest.json freeze_sha256 mismatches
            man_bad = dict(man, freeze_sha256='0' * 64)
            _write_json(fx['mv110_out'] / 'candidates_manifest.json', man_bad)
            with self.assertRaises(SystemExit):
                mv110.evaluate(
                    out=fx['mv110_out'],
                    mv84_dir=fx['mv84_dir'],
                    mv90_results_path=fx['mv90_results_path'],
                    mv92_dir=fx['mv92_dir'],
                    mv94_dir=fx['mv94_dir'],
                    mv104_dir=fx['mv104_dir'],
                    record_path=fx['record_path'],
                    expected_sha256=fx['expected_sha256'],
                    bootstrap_draws=20,
                )

    def test_evaluate_verdicts_all_branches_and_nan_inf_bool_safety(self) -> None:
        def _stat(fig, ci_lo=None, ci_hi=None):
            return {'figure': fig, 'ci_lo': ci_lo, 'ci_hi': ci_hi}

        def _base_slices():
            arms = {a: {'recall_at_5': _stat(0.61, 0.52, 0.70)} for a in mv110.ALL_ARMS}
            delta_keys = (
                [f'{a}_minus_mv104_evprior_oof' for a in mv110.RESCUE_ARMS]
                + [
                    'two_layer_evprior_qwen4_oof_minus_evprior_rerank_qwen4_35b',
                    'two_layer_evprior_qwen38_oof_minus_evprior_rerank_qwen38_27b',
                    'two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen',
                ]
            )
            deltas = {k: {'recall_at_5': _stat(0.0, -0.05, 0.05)} for k in delta_keys}
            return {
                'all_eligible': {'arms': dict(arms), 'deltas': dict(deltas)},
                'mv94_b2_74_slice': {'arms': dict(arms), 'deltas': dict(deltas)},
            }

        # All negative branches
        v0 = mv110.evaluate_verdicts(_base_slices())
        self.assertEqual(v0['g07_2_rescue_bar_verdict'], 'no_gain_over_mv104')
        self.assertEqual(v0['g07_2_two_layer_vs_rerank_only_verdict'], 'rerank_only_matches_or_beats_two_layer')
        self.assertEqual(v0['g07_2_b2_slice_bar_verdict'], 'b2_slice_below_g07_2_bar')

        # Axis 1: rescues_g07_2_bar requires BOTH figure >= 0.80 AND ci_lo >= 0.75 on a rescue arm
        s1 = _base_slices()
        s1['all_eligible']['arms']['evprior_rerank_qwen4_35b'] = {'recall_at_5': _stat(0.81, 0.74, 0.88)}
        self.assertEqual(mv110.evaluate_verdicts(s1)['g07_2_rescue_bar_verdict'], 'no_gain_over_mv104')
        s1['all_eligible']['arms']['evprior_rerank_qwen4_35b'] = {'recall_at_5': _stat(0.81, 0.75, 0.88)}
        self.assertEqual(mv110.evaluate_verdicts(s1)['g07_2_rescue_bar_verdict'], 'rescues_g07_2_bar')

        # Baseline clearing 0.80 does NOT trigger rescues_g07_2_bar
        s_base_only = _base_slices()
        s_base_only['all_eligible']['arms']['mv104_evprior_oof'] = {'recall_at_5': _stat(0.90, 0.85, 0.95)}
        self.assertEqual(mv110.evaluate_verdicts(s_base_only)['g07_2_rescue_bar_verdict'], 'no_gain_over_mv104')

        # Axis 1: beats_mv104_below_g07_2_bar
        s2 = _base_slices()
        s2['all_eligible']['deltas']['two_layer_evprior_2m_oof_minus_mv104_evprior_oof'] = {
            'recall_at_5': _stat(0.10, 0.02, 0.18),
        }
        self.assertEqual(mv110.evaluate_verdicts(s2)['g07_2_rescue_bar_verdict'], 'beats_mv104_below_g07_2_bar')

        # Axis 2: two_layer_beats_rerank_only
        s3 = _base_slices()
        s3['all_eligible']['deltas']['two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen'] = {
            'recall_at_5': _stat(0.05, 0.01, 0.09),
        }
        self.assertEqual(
            mv110.evaluate_verdicts(s3)['g07_2_two_layer_vs_rerank_only_verdict'],
            'two_layer_beats_rerank_only',
        )

        # Axis 3: b2_slice_clears_g07_2_bar
        s4 = _base_slices()
        s4['mv94_b2_74_slice']['arms']['evprior_rerank_2m_qwen'] = {'recall_at_5': _stat(0.80, 0.70, 0.89)}
        self.assertEqual(mv110.evaluate_verdicts(s4)['g07_2_b2_slice_bar_verdict'], 'b2_slice_clears_g07_2_bar')

        # Fail-closed on None / NaN / inf / bool
        for bad in (None, math.nan, math.inf, -math.inf, True):
            sb = _base_slices()
            sb['all_eligible']['arms']['evprior_rerank_qwen4_35b'] = {'recall_at_5': _stat(bad, bad, 0.99)}
            sb['all_eligible']['deltas']['evprior_rerank_qwen4_35b_minus_mv104_evprior_oof'] = {
                'recall_at_5': _stat(bad, bad, 0.99),
            }
            sb['all_eligible']['deltas']['two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen'] = {
                'recall_at_5': _stat(bad, bad, 0.99),
            }
            sb['mv94_b2_74_slice']['arms']['evprior_rerank_qwen4_35b'] = {'recall_at_5': _stat(bad, bad, 0.99)}
            vb = mv110.evaluate_verdicts(sb)
            self.assertEqual(vb['g07_2_rescue_bar_verdict'], 'no_gain_over_mv104')
            self.assertEqual(vb['g07_2_two_layer_vs_rerank_only_verdict'], 'rerank_only_matches_or_beats_two_layer')
            self.assertEqual(vb['g07_2_b2_slice_bar_verdict'], 'b2_slice_below_g07_2_bar')


if __name__ == '__main__':
    unittest.main()
