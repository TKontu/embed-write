"""Tests for MV-100 Step 1: D-112 MV-97 Trained-Hybrid Funnel & G-07.3 Local-Evidence Grounding."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_trained_misplacement_detector as mv97
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_slow_verifier_scaling import _build_synthetic_mv96_fixture


def _build_synthetic_mv100_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    seed: int = 100901,
) -> dict:
    """Build synthetic upstream fixture (26 pinned files) for MV-100 tests."""
    mv100_out = root / 'mv100-r313'
    record_path = root / 'mv100_prereg.json'

    if opaque_bytes_for_blindness:
        dirs = {
            'mv84': root / 'mv84-r313',
            'mv91': root / 'mv91-r313',
            'mv93': root / 'mv93-r313',
            'mv94': root / 'mv94-r313',
            'mv96': root / 'mv96-r313',
            'mv97': root / 'mv97-r313',
            'v3_units': root / 'epistemic-corpus-v3' / 'units',
            'v3_vectors': root / 'epistemic-dims' / 'v3-vectors',
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        file_groups = {
            'mv84': mv100.MV84_PINNED_FILES,
            'mv91': ('results.json',),
            'mv93': ('results.json',),
            'mv94': mv100.MV94_PINNED_FILES,
            'mv96': mv100.MV96_PINNED_FILES,
            'mv97': mv100.MV97_PINNED_FILES,
            'v3_units': ('units-sentence.jsonl',),
            'v3_vectors': mv100.V3_VECTORS_PINNED_FILES,
        }
        expected_sha256: dict[str, dict[str, str]] = {}
        for grp, names in file_groups.items():
            expected_sha256[grp] = {}
            for name in names:
                p = dirs[grp] / name
                p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_' + grp.encode('utf-8') + b'_' + name.encode('utf-8'))
                expected_sha256[grp][name] = _sha256_file(p)

        return {
            'mv84_dir': dirs['mv84'],
            'mv91_results_path': dirs['mv91'] / 'results.json',
            'mv93_results_path': dirs['mv93'] / 'results.json',
            'mv94_dir': dirs['mv94'],
            'mv96_dir': dirs['mv96'],
            'mv97_dir': dirs['mv97'],
            'units_path': dirs['v3_units'] / 'units-sentence.jsonl',
            'vectors_dir': dirs['v3_vectors'],
            'mv100_out': mv100_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Full runnable synthetic MV-84 + MV-91 + MV-93 + MV-94 + MV-96 + MV-97 stack
    fx96 = _build_synthetic_mv96_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        seed=seed,
    )
    mv94_dir = fx96['mv94_dir']
    mv84_dir = fx96['mv84_dir']
    mv91_results_path = fx96['mv91_results_path']
    mv93_results_path = fx96['mv93_results_path']
    mv96_dir = fx96['mv96_out']
    units_path = next(root.rglob('units-sentence.jsonl'))
    vectors_dir = next(root.rglob('vectors-sentence.npy')).parent
    manifest94 = fx96['manifest']

    # Freeze MV-96 and populate synthetic MV-96 journals + results.json
    mv96.freeze(
        mv94_dir=mv94_dir,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        out=mv96_dir,
        record_path=fx96['record_path'],
        expected_sha256=fx96['expected_sha256'],
    )
    rng = np.random.default_rng(seed + 17)
    for arm, alias, pos_lo, neg_hi in (
        ('qwen4_35b', 'c0.qwen4-35b-a3b-iq4', 4, 3),
        ('qwen38_27b', 'c0.qwen3.8-27b-hq', 3, 3),
    ):
        with (mv96_dir / f'part_a_{arm}.jsonl').open('w', encoding='utf-8') as jf:
            for it in manifest94['part_a']['funnel_items']:
                is_pos = it['y'] == 1
                sc = int(rng.integers(pos_lo, 6)) if is_pos else int(rng.integers(0, neg_hi))
                row = {
                    'item_id': it['item_id'],
                    'part': 'A',
                    'model_arm': arm,
                    'status': 'ok',
                    'parsed': {
                        'misplaced': sc >= 4,
                        'score': sc,
                        'better_paragraph': it['true_home_paragraph'] if (sc >= 4 and is_pos) else None,
                    },
                    'attempts': 1,
                    'schema_fallback': False,
                    'parse_repaired': False,
                    'model': alias,
                    'lease_id': f'test-mv96-{arm}',
                }
                jf.write(json.dumps(row) + '\n')
        with (mv96_dir / f'part_b_{arm}.jsonl').open('w', encoding='utf-8') as jf:
            for it in manifest94['part_b']['b1_items'] + manifest94['part_b']['b2_items']:
                is_abl = it.get('condition') == 'ablated'
                sev = 3 if is_abl else 2
                row = {
                    'item_id': it['item_id'],
                    'part': 'B',
                    'model_arm': arm,
                    'status': 'ok',
                    'parsed': {
                        'unsupported': bool(is_abl),
                        'severity': sev,
                        'reason_code': 'empirical_claim_no_citation_or_data' if is_abl else 'supported_in_paragraph',
                    },
                    'attempts': 1,
                    'schema_fallback': False,
                    'parse_repaired': False,
                    'model': alias,
                    'lease_id': f'test-mv96-{arm}',
                }
                jf.write(json.dumps(row) + '\n')

    mv96_res = mv96.evaluate(
        out=mv96_dir,
        mv94_dir=mv94_dir,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        record_path=fx96['record_path'],
        expected_sha256=fx96['expected_sha256'],
        bootstrap_draws=10,
        check_parity=True,
    )

    # Create synthetic MV-97 freeze.json, oof_predictions.npz, and results.json
    mv97_dir = root / 'mv97-r313'
    mv97_dir.mkdir(parents=True, exist_ok=True)
    pa_meta = manifest94['part_a']['all_items_meta']
    bge = np.asarray([m['bge_centred_loo'] for m in pa_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_meta]
    all_docs = list(manifest94['all_docs'])
    fold_of_doc = {k: int(v) for k, v in manifest94['fold_of_doc'].items()}

    # Synthetic ModernBERT logits: strong separation on y_a so r80 funnel admits new positives
    rng97 = np.random.default_rng(seed + 97)
    trained_logits = np.where(y_a == 1, 2.2, -1.5) + rng97.normal(0.0, 0.7, size=len(y_a))
    trained_probs = 1.0 / (1.0 + np.exp(-trained_logits))

    np.savez(
        mv97_dir / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in pa_meta]),
        logits=trained_logits,
        probs=trained_probs,
        y=y_a,
        folds=folds_a,
        bge_centred_loo=bge,
        doc_ids=np.asarray(docs_a),
    )
    hybrid_oof, _ = mv97._fit_hybrid_oof(bge, trained_logits, y_a, folds_a, n_folds=slow.N_FOLDS)
    from experiments import d112_5x_g05_operational_rescue as rescue
    mv97_arms = {
        'fast_bge_centred_loo': rescue.evaluate_oof_operational_metrics_safe(
            bge, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv97.BOOT_SEED,
        ),
        'trained_modernbert_base': rescue.evaluate_oof_operational_metrics_safe(
            trained_logits, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv97.BOOT_SEED,
        ),
        'hybrid_trained_bge_oof': rescue.evaluate_oof_operational_metrics_safe(
            hybrid_oof, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv97.BOOT_SEED,
        ),
    }
    _write_json(mv97_dir / 'freeze.json', {'row': 'MV-97', 'gate': mv97.GATE, 'step2_run': False})
    _write_json(mv97_dir / 'results.json', {'row': 'MV-97', 'gate': mv97.GATE, 'arms': mv97_arms})

    # Ensure MV-91 results.json has exact fast_bge_centred_loo metrics for parity check
    _write_json(
        mv91_results_path,
        {
            'part_a_placement': {
                'task_a1_1to1': {
                    'arms': {'bge_centred_loo': mv97_arms['fast_bge_centred_loo']},
                },
            },
        },
    )

    expected_sha256 = {
        'mv84': {name: _sha256_file(mv84_dir / name) for name in mv100.MV84_PINNED_FILES},
        'mv91': {'results.json': _sha256_file(mv91_results_path)},
        'mv93': {'results.json': _sha256_file(mv93_results_path)},
        'mv94': {name: _sha256_file(mv94_dir / name) for name in mv100.MV94_PINNED_FILES},
        'mv96': {name: _sha256_file(mv96_dir / name) for name in mv100.MV96_PINNED_FILES},
        'mv97': {name: _sha256_file(mv97_dir / name) for name in mv100.MV97_PINNED_FILES},
        'v3_units': {'units-sentence.jsonl': _sha256_file(units_path)},
        'v3_vectors': {name: _sha256_file(vectors_dir / name) for name in mv100.V3_VECTORS_PINNED_FILES},
    }
    return {
        'mv84_dir': mv84_dir,
        'mv91_results_path': mv91_results_path,
        'mv93_results_path': mv93_results_path,
        'mv94_dir': mv94_dir,
        'mv96_dir': mv96_dir,
        'mv97_dir': mv97_dir,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'mv100_out': mv100_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'manifest94': manifest94,
        'mv96_results': mv96_res,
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


def _common_kwargs(fx: dict) -> dict:
    return dict(
        mv84_dir=fx['mv84_dir'],
        mv91_results_path=fx['mv91_results_path'],
        mv93_results_path=fx['mv93_results_path'],
        mv94_dir=fx['mv94_dir'],
        mv96_dir=fx['mv96_dir'],
        mv97_dir=fx['mv97_dir'],
        units_path=fx['units_path'],
        vectors_dir=fx['vectors_dir'],
        out=fx['mv100_out'],
        record_path=fx['record_path'],
        expected_sha256=fx['expected_sha256'],
    )


class TestMV100FunnelAndLocalGrounding(unittest.TestCase):
    def test_step1_blindness_hashes_26_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv100_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv100.freeze(**_common_kwargs(fx))
                ver = mv100.verify_freeze(**_common_kwargs(fx))

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in fx['mv100_out'].iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 26)

            # Extra Step-2 file rejected unless allow_step2_outputs=True
            (fx['mv100_out'] / 'funnel_manifest.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv100.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=False)
            ver2 = mv100.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)
            self.assertTrue(ver2['ok'])
            (fx['mv100_out'] / 'funnel_manifest.json').unlink()

            # Tampering any upstream byte fails closed
            (fx['mv97_dir'] / 'oof_predictions.npz').write_bytes(b'TAMPERED')
            with self.assertRaises(SystemExit):
                mv100.verify_freeze(**_common_kwargs(fx))

    def test_build_funnel_oof_r80_and_r75_fallback_and_prompt_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv100_fixture(Path(td))
            mv100.freeze(**_common_kwargs(fx))

            manifest = mv100.build_funnel(**_common_kwargs(fx), check_parity=True)
            self.assertEqual(manifest['part_a']['funnel_recall_target_used'], 0.80)
            self.assertIs(manifest['part_a']['fallback_triggered'], False)
            self.assertTrue(manifest['build_parity_check']['ok'])
            self.assertGreater(manifest['part_a']['n_funnel_candidates'], 0)
            self.assertEqual(manifest['part_b']['n_b1_items'], fx['manifest94']['part_b']['n_b1_items'])
            self.assertEqual(manifest['part_b']['n_b2_items'], fx['manifest94']['part_b']['n_b2_items'])
            for it in manifest['part_a']['funnel_items']:
                self.assertEqual(len(it['prompt_sha256']), 64)

            # Tight cap triggers deterministic r75 fallback
            cap = max(1, manifest['part_a']['n_funnel_candidates'] - 1)
            manifest_fb = mv100.build_funnel(**_common_kwargs(fx), funnel_max_items=cap, check_parity=True)
            self.assertEqual(manifest_fb['part_a']['funnel_recall_target_used'], 0.75)
            self.assertIs(manifest_fb['part_a']['fallback_triggered'], True)

            # Mutating an overlapping mv94 funnel item's paragraph fails closed on prompt hash mismatch
            m94_path = fx['mv94_dir'] / 'funnel_manifest.json'
            m94 = json.loads(m94_path.read_text(encoding='utf-8'))
            overlap_ids = {it['item_id'] for it in manifest['part_a']['funnel_items']}
            mutated = False
            for it in m94['part_a']['funnel_items']:
                if it['item_id'] in overlap_ids:
                    it['paragraphs'][0][0] = it['paragraphs'][0][0] + ' MUTATED_SENTENCE'
                    mutated = True
                    break
            self.assertTrue(mutated)
            m94_path.write_text(json.dumps(m94), encoding='utf-8')
            fx['expected_sha256']['mv94']['funnel_manifest.json'] = _sha256_file(m94_path)
            (fx['mv100_out'] / 'funnel_manifest.json').unlink()
            mv100.freeze(**_common_kwargs(fx))
            with self.assertRaises(SystemExit) as ctx:
                mv100.build_funnel(**_common_kwargs(fx), check_parity=True)
            self.assertIn('prompt', str(ctx.exception).lower())

    def test_part_b_local_prompt_strictly_paragraph_only_and_validator(self) -> None:
        item = {
            'item_id': 'B2_pair0001_ablated',
            'pair_id': 'B2_pair0001',
            'subtask': 'b2',
            'condition': 'ablated',
            'doc': 'SYNTH_DOC_SECRET_ID',
            'section': 'SYNTH_SECTION_SECRET_HEADING',
            'target_para_idx': 1,
            'n_removed_support_sents': 2,
            'paragraphs': [
                ['SENTINEL_PARA_ZERO_MUST_NOT_APPEAR.'],
                ['Target empirical claim sentence A.', 'Target sentence B.'],
                ['SENTINEL_PARA_TWO_MUST_NOT_APPEAR.'],
            ],
        }
        prompt = mv100.format_part_b_local_prompt(item)
        self.assertIn('<<<TARGET_PARAGRAPH>>>', prompt)
        self.assertIn('<<</TARGET_PARAGRAPH>>>', prompt)
        self.assertIn('Target empirical claim sentence A. Target sentence B.', prompt)
        for forbidden in (
            'SENTINEL_PARA_ZERO_MUST_NOT_APPEAR',
            'SENTINEL_PARA_TWO_MUST_NOT_APPEAR',
            'SYNTH_DOC_SECRET_ID',
            'SYNTH_SECTION_SECRET_HEADING',
            'B2_pair0001',
            'ablated',
            'n_removed_support_sents',
            'P1:',
            'P2:',
            'P3:',
        ):
            self.assertNotIn(forbidden, prompt)

        valid = {
            'has_empirical_claim': True,
            'local_evidence_present': False,
            'evidence_count': 0,
            'unsupported': True,
            'severity': 5,
            'reason_code': 'no_local_evidence',
        }
        self.assertEqual(mv100.validate_part_b_local_response(valid), valid)
        for bad in (
            {**valid, 'severity': True},
            {**valid, 'severity': 6},
            {**valid, 'evidence_count': -1},
            {**valid, 'evidence_count': False},
            {**valid, 'reason_code': 'supported_in_section'},
            {**valid, 'has_empirical_claim': 'yes'},
        ):
            self.assertIsNone(mv100.validate_part_b_local_response(bad))

    def test_verify_loopback_arm_guard_reuse_think_truncation_resume_and_d089_unload(self) -> None:
        self.assertEqual(mv100.MAX_TOKENS_BY_ARM['qwen4_35b'], 16384)
        self.assertEqual(mv100.MAX_TOKENS_BY_ARM['qwen38_27b'], 8192)
        self.assertEqual(mv100.HTTP_TIMEOUT, 600.0)

        # D-089 unload command syntax check and gq status routing regex check
        for arm in mv100.MODEL_ARMS:
            cmd = mv100.build_d089_unload_command(arm)
            syn = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, msg=f'bash -n failed for {arm}: {syn.stderr}')
            base = str(mv100.MODEL_ARM_SPECS[arm]['claim']).removeprefix('llm=')
            pat = re.compile(rf'llm=(c[02]\.)?{re.escape(base)}(->c[02]\.{re.escape(base)})?( |$)')
            for line in (
                f'abc123 granted x llm={base} until 01:00',
                f'abc123 granted x llm=c0.{base} until 01:00',
                f'abc123 granted x llm=c2.{base} until 01:00',
                f'abc123 granted x llm={base}->c0.{base} until 01:00',
                f'abc123 granted x llm={base}->c2.{base} until 01:00',
            ):
                self.assertIsNotNone(pat.search(line), msg=f'failed to match {line}')
            self.assertIsNone(pat.search(f'abc123 granted x llm={base}-extra until 01:00'))

        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv100_fixture(Path(td))
            mv100.freeze(**_common_kwargs(fx))
            manifest = mv100.build_funnel(**_common_kwargs(fx), check_parity=True)

            # Fail-closed GQ_MODEL vs --model-arm guard
            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease-1', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'}, clear=False):
                with self.assertRaises(SystemExit) as ctx:
                    mv100.verify(
                        'qwen4_35b',
                        **_common_kwargs(fx),
                        base_url='http://127.0.0.1:9292',
                        allow_loopback_test=False,
                    )
                self.assertIn('does not match arm', str(ctx.exception))

            # Loopback fake LLM: injects <think> once and finish_reason=length truncation once on live Part B
            call_seen = {'truncated_once': False, 'think_once': False}

            def _handler(call_idx: int, body: dict):
                self.assertEqual(body['max_tokens'], 16384)
                usr = body['messages'][1]['content']
                if '<<<TARGET_PARAGRAPH>>>' in usr:
                    if not call_seen['truncated_once'] and call_idx >= 4:
                        call_seen['truncated_once'] = True
                        return 200, {
                            'choices': [{
                                'message': {'content': '<think>long reasoning cut off'},
                                'finish_reason': 'length',
                            }],
                        }
                    payload_json = json.dumps({
                        'has_empirical_claim': True,
                        'local_evidence_present': False,
                        'evidence_count': 0,
                        'unsupported': True,
                        'severity': 4,
                        'reason_code': 'no_local_evidence',
                    })
                    if not call_seen['think_once'] and call_idx >= 4:
                        call_seen['think_once'] = True
                        text = f'<think>checking local evidence</think>\n{payload_json}'
                    else:
                        text = payload_json
                    return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}
                payload_json = json.dumps({'misplaced': True, 'score': 4, 'better_paragraph': 1})
                return 200, {'choices': [{'message': {'content': payload_json}, 'finish_reason': 'stop'}]}

            server, url, state = _start_fake_llm_server(_handler)
            try:
                summary = mv100.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                n_funnel = manifest['part_a']['n_funnel_candidates']
                n_b = manifest['part_b']['n_b1_items'] + manifest['part_b']['n_b2_items']
                self.assertTrue(summary['smoke_ok'])
                self.assertEqual(summary['total_funnel_items'], n_funnel)
                self.assertGreater(summary['reused_from_mv96_count'], 0)
                self.assertEqual(summary['reused_from_mv96_count'] + summary['fresh_queried_count'], n_funnel)
                self.assertEqual(summary['items_failed'], 0)
                self.assertGreaterEqual(summary['truncated_max_tokens'], 1)
                self.assertGreaterEqual(summary['parse_repairs'], 1)
                expected_http = 3 + summary['fresh_queried_count'] + n_b + 1  # +1 for the single forced truncation retry
                self.assertEqual(len(state['requests']), expected_http)

                # Idempotent resume sends 0 new HTTP requests
                reqs_before = len(state['requests'])
                summary_resume = mv100.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(state['requests']), reqs_before)
                self.assertEqual(summary_resume['requests_sent'], 0)
                self.assertEqual(summary_resume['reused_from_mv96_count'], summary['reused_from_mv96_count'])
                self.assertEqual(summary_resume['total_funnel_items'], n_funnel)
            finally:
                server.shutdown()
                server.server_close()

            # Fail-closed when an overlapping MV-96 entry has non-ok status
            j96_path = fx['mv96_dir'] / 'part_a_qwen38_27b.jsonl'
            rows = [json.loads(line) for line in j96_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            overlap_ids = {it['item_id'] for it in manifest['part_a']['funnel_items']}
            for r in rows:
                if r['item_id'] in overlap_ids:
                    r['status'] = 'error'
                    r['parsed'] = None
                    break
            j96_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            fx['expected_sha256']['mv96']['part_a_qwen38_27b.jsonl'] = _sha256_file(j96_path)
            # Re-freeze cleanly for this negative check
            for p in list(fx['mv100_out'].iterdir()):
                if p.name != 'funnel_manifest.json':
                    p.unlink()
            (fx['mv100_out'] / 'funnel_manifest.json').unlink()
            mv100.freeze(**_common_kwargs(fx))
            mv100.build_funnel(**_common_kwargs(fx), check_parity=True)
            with self.assertRaises(SystemExit) as ctx:
                mv100.verify(
                    'qwen38_27b',
                    **_common_kwargs(fx),
                    base_url='http://127.0.0.1:9292',
                    allow_loopback_test=True,
                )
            self.assertIn('mv-96', str(ctx.exception).lower())

    def test_evaluate_oof_logistic_parity_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv100_fixture(Path(td))
            mv100.freeze(**_common_kwargs(fx))
            manifest = mv100.build_funnel(**_common_kwargs(fx), check_parity=True)

            # Populate both qwen4_35b and qwen38_27b MV-100 journals
            rng = np.random.default_rng(100999)
            for arm, alias in (('qwen4_35b', 'c0.qwen4-35b-a3b-iq4'), ('qwen38_27b', 'c0.qwen3.8-27b-hq')):
                with (fx['mv100_out'] / f'part_a_{arm}.jsonl').open('w', encoding='utf-8') as jf:
                    for it in manifest['part_a']['funnel_items']:
                        is_pos = it['y'] == 1
                        sc = 5 if is_pos else int(rng.integers(0, 3))
                        jf.write(json.dumps({
                            'item_id': it['item_id'],
                            'part': 'A',
                            'model_arm': arm,
                            'status': 'ok',
                            'parsed': {
                                'misplaced': sc >= 4,
                                'score': sc,
                                'better_paragraph': it['true_home_paragraph'] if is_pos else None,
                            },
                            'model': alias,
                        }) + '\n')
                with (fx['mv100_out'] / f'part_b_{arm}.jsonl').open('w', encoding='utf-8') as jf:
                    for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']:
                        is_abl = it.get('condition') == 'ablated'
                        sev = 5 if is_abl else 1
                        jf.write(json.dumps({
                            'item_id': it['item_id'],
                            'part': 'B',
                            'model_arm': arm,
                            'status': 'ok',
                            'parsed': {
                                'has_empirical_claim': True,
                                'local_evidence_present': not is_abl,
                                'evidence_count': 0 if is_abl else 2,
                                'unsupported': bool(is_abl),
                                'severity': sev,
                                'reason_code': 'no_local_evidence' if is_abl else 'grounded',
                            },
                            'model': alias,
                        }) + '\n')

            res = mv100.evaluate(**_common_kwargs(fx), bootstrap_draws=20, check_parity=True)
            self.assertTrue(res['parity_check']['ok'])
            self.assertLessEqual(res['parity_check']['max_abs_diff'], mv100.PARITY_ATOL)
            self.assertGreater(res['parity_check']['checked_fields'], 40)

            # Check OOF 3-feature and 4-feature logistic fold weights
            oof_folds = res['part_a_placement']['two_layer_oof_folds']
            self.assertEqual(len(oof_folds['two_layer_mv97_qwen4_oof']['0']['weights']), 3)
            self.assertEqual(len(oof_folds['two_layer_mv97_qwen38_oof']['0']['weights']), 3)
            self.assertEqual(len(oof_folds['two_layer_mv97_qwen2m_oof']['0']['weights']), 4)

            for arm_name in (
                'fast_bge_centred_loo',
                'mv97_trained_modernbert_base',
                'mv97_hybrid_trained_bge_oof',
                'mv96_bge_funnel_qwen4',
                'mv96_bge_funnel_qwen38',
                'mv96_bge_funnel_2m_qwen',
                'mv100_mv97_funnel_qwen4',
                'mv100_mv97_funnel_qwen38',
                'mv100_mv97_funnel_2m_qwen',
                'two_layer_mv97_qwen4_oof',
                'two_layer_mv97_qwen38_oof',
                'two_layer_mv97_qwen2m_oof',
            ):
                self.assertIn(arm_name, res['part_a_placement']['arms'])

            for arm_b in (
                'mv94_gemma_26b',
                'mv96_generic_qwen4_35b',
                'mv96_generic_qwen38_27b',
                'grounded_qwen4_35b',
                'grounded_qwen38_27b',
                'grounded_2m_qwen',
            ):
                self.assertIn(arm_b, res['part_b_unsupported']['arms'])
            self.assertIn('grounded_2m_qwen_diagnostics', res['part_b_unsupported'])
            self.assertEqual(set(res['verdicts']), {
                'mv97_funnel_placement_verdict',
                'local_grounding_ablation_verdict',
                'local_grounding_unsupported_verdict',
            })

    def test_evaluate_verdicts_all_three_axes_exhaustive(self) -> None:
        def _mk_a_arm(p50: float, r50: float, ff50: float) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _mk_diff_a(d_pr_lo: float, d_r1_lo: float) -> dict:
            return {
                'delta_pr_auc': {'ci_lo': d_pr_lo},
                'delta_recall_at_1ff': {'ci_lo': d_r1_lo},
            }

        def _mk_b_arm(d_flag_lo: float, auc: float, auc_lo: float, bin_fpd: float, sev4_fpd: float) -> dict:
            return {
                'b1_unperturbed': {
                    'unsupported_binary': {'flags_per_doc': {'mean': bin_fpd}},
                    'severity_ge_4': {'flags_per_doc': {'mean': sev4_fpd}},
                },
                'b2_ablation': {
                    'delta_flag_rate': {'ci_lo': d_flag_lo},
                    'ablation_roc_auc': {'figure': auc, 'ci_lo': auc_lo},
                },
            }

        def _base_inputs():
            part_a = {
                'arms': {arm: _mk_a_arm(0.40, 0.50, 2.0) for arm in mv100.PRIMARY_PLACEMENT_ARMS},
                'paired_diffs_vs_mv96_bge_funnel': {
                    f'{arm}_minus_mv96_bge_funnel_2m_qwen': _mk_diff_a(-0.01, -0.01)
                    for arm in mv100.PRIMARY_PLACEMENT_ARMS
                },
            }
            part_b = {
                'arms': {arm: _mk_b_arm(-0.05, 0.55, 0.45, 20.0, 15.0) for arm in mv100.PRIMARY_PART_B_ARMS},
                'paired_diffs_vs_generic': {
                    f'{arm}_minus_{base}': {'delta_ablation_roc_auc': {'ci_lo': -0.02}}
                    for arm in mv100.PRIMARY_PART_B_ARMS
                    for base in mv100.PART_B_GENERIC_BASELINES
                },
            }
            return part_a, part_b

        # Case 1: all null / no gain / unrescued
        pa, pb = _base_inputs()
        # Even if binary flags_per_doc <= 10.0, unverified ablation MUST stay unsupported_unrescued_or_insensitive
        pb['arms']['grounded_qwen4_35b']['b1_unperturbed']['unsupported_binary']['flags_per_doc']['mean'] = 2.0
        v = mv100.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv97_funnel_placement_verdict'], 'no_gain_over_mv96_bge_funnel')
        self.assertEqual(v['local_grounding_ablation_verdict'], 'ablation_signal_weak_or_null')
        self.assertEqual(v['local_grounding_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # Case 2: improves below bar on A & B
        pa, pb = _base_inputs()
        pa['paired_diffs_vs_mv96_bge_funnel']['two_layer_mv97_qwen2m_oof_minus_mv96_bge_funnel_2m_qwen'] = _mk_diff_a(0.05, 0.04)
        for base in mv100.PART_B_GENERIC_BASELINES:
            pb['paired_diffs_vs_generic'][f'grounded_2m_qwen_minus_{base}'] = {'delta_ablation_roc_auc': {'ci_lo': 0.03}}
        v = mv100.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv97_funnel_placement_verdict'], 'beats_mv96_bge_funnel_below_g05_bar')
        self.assertEqual(v['local_grounding_ablation_verdict'], 'ablation_improved_below_bar')
        self.assertEqual(v['local_grounding_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # Case 3: rescues G-05 bar, verifies ablation, severity>=4 gating rescues unsupported (not binary)
        pa, pb = _base_inputs()
        pa['arms']['mv100_mv97_funnel_2m_qwen'] = _mk_a_arm(0.75, 0.55, 0.8)
        pb['arms']['grounded_qwen4_35b'] = _mk_b_arm(0.15, 0.72, 0.61, 14.0, 8.5)
        v = mv100.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv97_funnel_placement_verdict'], 'rescues_placement_to_g05_bar')
        self.assertEqual(v['local_grounding_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v['local_grounding_unsupported_verdict'], 'severity_gating_reduces_to_actionable_bar')

        # Case 4: verified ablation + binary unsupported <= 10.0 -> reduces_unsupported_to_actionable_bar
        pa, pb = _base_inputs()
        pb['arms']['grounded_2m_qwen'] = _mk_b_arm(0.20, 0.80, 0.68, 6.5, 4.0)
        v = mv100.evaluate_verdicts(pa, pb)
        self.assertEqual(v['local_grounding_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v['local_grounding_unsupported_verdict'], 'reduces_unsupported_to_actionable_bar')


if __name__ == '__main__':
    unittest.main()
