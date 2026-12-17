"""Tests for MV-103 Step 1: D-112 MV-99 Hybrid Funnel (r85) & Decoupled G-07.3 Local-Grounding Verifier."""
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

from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_mv97_funnel_and_local_grounding import _build_synthetic_mv100_fixture


def _build_synthetic_mv103_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    seed: int = 103901,
) -> dict:
    """Build synthetic upstream fixture (36 pinned files) for MV-103 tests."""
    mv103_out = root / 'mv103-r313'
    record_path = root / 'mv103_prereg.json'

    if opaque_bytes_for_blindness:
        dirs = {
            'mv84': root / 'mv84-r313',
            'mv91': root / 'mv91-r313',
            'mv93': root / 'mv93-r313',
            'mv94': root / 'mv94-r313',
            'mv96': root / 'mv96-r313',
            'mv97': root / 'mv97-r313',
            'mv99': root / 'mv99-r313',
            'mv100': root / 'mv100-r313',
            'v3_units': root / 'epistemic-corpus-v3' / 'units',
            'v3_vectors': root / 'epistemic-dims' / 'v3-vectors',
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        file_groups = {
            'mv84': mv103.MV84_PINNED_FILES,
            'mv91': ('results.json',),
            'mv93': ('results.json',),
            'mv94': mv103.MV94_PINNED_FILES,
            'mv96': mv103.MV96_PINNED_FILES,
            'mv97': mv103.MV97_PINNED_FILES,
            'mv99': mv103.MV99_PINNED_FILES,
            'mv100': mv103.MV100_PINNED_FILES,
            'v3_units': ('units-sentence.jsonl',),
            'v3_vectors': mv103.V3_VECTORS_PINNED_FILES,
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
            'mv99_dir': dirs['mv99'],
            'mv100_dir': dirs['mv100'],
            'units_path': dirs['v3_units'] / 'units-sentence.jsonl',
            'vectors_dir': dirs['v3_vectors'],
            'mv103_out': mv103_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build full runnable MV-84..MV-97 stack via MV-100 fixture helper
    fx100 = _build_synthetic_mv100_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        seed=seed,
    )
    mv84_dir = fx100['mv84_dir']
    mv91_results_path = fx100['mv91_results_path']
    mv93_results_path = fx100['mv93_results_path']
    mv94_dir = fx100['mv94_dir']
    mv96_dir = fx100['mv96_dir']
    mv97_dir = fx100['mv97_dir']
    mv100_dir = fx100['mv100_out']
    units_path = fx100['units_path']
    vectors_dir = fx100['vectors_dir']
    manifest94 = fx100['manifest94']

    # Run synthetic MV-100 freeze + build_funnel + populate MV-100 journals (reusing MV-96 on overlap!) + evaluate
    mv100_kw = dict(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        out=mv100_dir,
        record_path=fx100['record_path'],
        expected_sha256=fx100['expected_sha256'],
    )
    mv100.freeze(**mv100_kw)
    manifest100 = mv100.build_funnel(**mv100_kw, check_parity=True)

    rng100 = np.random.default_rng(seed + 100)
    for arm, alias in (('qwen4_35b', 'c0.qwen4-35b-a3b-iq4'), ('qwen38_27b', 'c0.qwen3.8-27b-hq')):
        mv96_rows = {
            r['item_id']: r['parsed']
            for r in (
                json.loads(line)
                for line in (mv96_dir / f'part_a_{arm}.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            )
            if r.get('status') == 'ok'
        }
        with (mv100_dir / f'part_a_{arm}.jsonl').open('w', encoding='utf-8') as jf:
            for it in manifest100['part_a']['funnel_items']:
                iid = it['item_id']
                if iid in mv96_rows:
                    parsed = mv96_rows[iid]
                    reused = True
                else:
                    is_pos = it['y'] == 1
                    sc = 5 if is_pos else int(rng100.integers(0, 3))
                    parsed = {
                        'misplaced': sc >= 4,
                        'score': sc,
                        'better_paragraph': it['true_home_paragraph'] if (sc >= 4 and is_pos) else None,
                    }
                    reused = False
                jf.write(json.dumps({
                    'item_id': iid,
                    'part': 'A',
                    'model_arm': arm,
                    'status': 'ok',
                    'reused_from_mv96': reused,
                    'parsed': parsed,
                    'model': alias,
                }) + '\n')
        with (mv100_dir / f'part_b_{arm}.jsonl').open('w', encoding='utf-8') as jf:
            for it in manifest100['part_b']['b1_items'] + manifest100['part_b']['b2_items']:
                is_abl = it.get('condition') == 'ablated'
                sev = 4 if is_abl else 1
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

    mv100_res = mv100.evaluate(**mv100_kw, bootstrap_draws=10, check_parity=True)

    # Create synthetic MV-99 freeze.json, oof_predictions.npz, and results.json
    mv99_dir = root / 'mv99-r313'
    mv99_dir.mkdir(parents=True, exist_ok=True)
    pa_meta = manifest94['part_a']['all_items_meta']
    bge = np.asarray([m['bge_centred_loo'] for m in pa_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_meta]
    all_docs = list(manifest94['all_docs'])
    fold_of_doc = {k: int(v) for k, v in manifest94['fold_of_doc'].items()}

    with np.load(mv97_dir / 'oof_predictions.npz', allow_pickle=False) as npz97:
        mv97_logits = np.asarray(npz97['logits'], dtype=np.float64)

    rng99 = np.random.default_rng(seed + 99)
    mv99_logits = np.where(y_a == 1, 2.6, -1.7) + rng99.normal(0.0, 0.65, size=len(y_a))
    mv99_probs = 1.0 / (1.0 + np.exp(-mv99_logits))
    np.savez(
        mv99_dir / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in pa_meta]),
        logits=mv99_logits,
        probs=mv99_probs,
        y=y_a,
        folds=folds_a,
        bge_centred_loo=bge,
        doc_ids=np.asarray(docs_a),
    )
    hybrid_mv99_oof, _ = mv99._fit_oof_logistic(
        [bge, mv97_logits, mv99_logits],
        y_a,
        folds_a,
        n_folds=slow.N_FOLDS,
        arm_name='hybrid_mv84_large_mv97_bge_oof',
    )
    mv99_arms = {
        'fast_bge_centred_loo': rescue.evaluate_oof_operational_metrics_safe(
            bge, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv99.BOOT_SEED,
        ),
        'mv84_init_modernbert_large': rescue.evaluate_oof_operational_metrics_safe(
            mv99_logits, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv99.BOOT_SEED,
        ),
        'hybrid_mv84_large_mv97_bge_oof': rescue.evaluate_oof_operational_metrics_safe(
            hybrid_mv99_oof, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv99.BOOT_SEED,
        ),
    }
    _write_json(mv99_dir / 'freeze.json', {'row': 'MV-99', 'gate': mv99.GATE, 'step2_run': False})
    _write_json(mv99_dir / 'results.json', {'row': 'MV-99', 'gate': mv99.GATE, 'arms': mv99_arms})

    expected_sha256 = {
        'mv84': {name: _sha256_file(mv84_dir / name) for name in mv103.MV84_PINNED_FILES},
        'mv91': {'results.json': _sha256_file(mv91_results_path)},
        'mv93': {'results.json': _sha256_file(mv93_results_path)},
        'mv94': {name: _sha256_file(mv94_dir / name) for name in mv103.MV94_PINNED_FILES},
        'mv96': {name: _sha256_file(mv96_dir / name) for name in mv103.MV96_PINNED_FILES},
        'mv97': {name: _sha256_file(mv97_dir / name) for name in mv103.MV97_PINNED_FILES},
        'mv99': {name: _sha256_file(mv99_dir / name) for name in mv103.MV99_PINNED_FILES},
        'mv100': {name: _sha256_file(mv100_dir / name) for name in mv103.MV100_PINNED_FILES},
        'v3_units': {'units-sentence.jsonl': _sha256_file(units_path)},
        'v3_vectors': {name: _sha256_file(vectors_dir / name) for name in mv103.V3_VECTORS_PINNED_FILES},
    }
    return {
        'mv84_dir': mv84_dir,
        'mv91_results_path': mv91_results_path,
        'mv93_results_path': mv93_results_path,
        'mv94_dir': mv94_dir,
        'mv96_dir': mv96_dir,
        'mv97_dir': mv97_dir,
        'mv99_dir': mv99_dir,
        'mv100_dir': mv100_dir,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'mv103_out': mv103_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'manifest94': manifest94,
        'manifest100': manifest100,
        'mv100_results': mv100_res,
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
        mv99_dir=fx['mv99_dir'],
        mv100_dir=fx['mv100_dir'],
        units_path=fx['units_path'],
        vectors_dir=fx['vectors_dir'],
        out=fx['mv103_out'],
        record_path=fx['record_path'],
        expected_sha256=fx['expected_sha256'],
    )


class TestMV103FunnelAndDecoupledGrounding(unittest.TestCase):
    def test_step1_blindness_hashes_36_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv103_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv103.freeze(**_common_kwargs(fx))
                ver = mv103.verify_freeze(**_common_kwargs(fx))

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in fx['mv103_out'].iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 36)

            # Extra Step-2 file rejected unless allow_step2_outputs=True
            (fx['mv103_out'] / 'funnel_manifest.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv103.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=False)
            ver2 = mv103.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)
            self.assertTrue(ver2['ok'])
            (fx['mv103_out'] / 'funnel_manifest.json').unlink()

            # Tampering any upstream byte fails closed
            (fx['mv99_dir'] / 'oof_predictions.npz').write_bytes(b'TAMPERED_MV99')
            with self.assertRaises(SystemExit):
                mv103.verify_freeze(**_common_kwargs(fx))

    def test_build_funnel_oof_r85_r80_fallback_two_source_provenance_and_prompt_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv103_fixture(Path(td))
            mv103.freeze(**_common_kwargs(fx))

            manifest = mv103.build_funnel(**_common_kwargs(fx), check_parity=True)
            self.assertEqual(manifest['part_a']['funnel_recall_target_used'], 0.85)
            self.assertIs(manifest['part_a']['fallback_triggered'], False)
            self.assertTrue(manifest['build_parity_check']['ok'])
            self.assertGreater(manifest['part_a']['n_funnel_candidates'], 0)
            self.assertEqual(
                manifest['part_a']['n_reusable_total'] + manifest['part_a']['n_delta_new_candidates'],
                manifest['part_a']['n_funnel_candidates'],
            )
            self.assertEqual(manifest['part_b']['n_b1_items'], fx['manifest94']['part_b']['n_b1_items'])
            self.assertEqual(manifest['part_b']['n_b2_items'], fx['manifest94']['part_b']['n_b2_items'])
            for it in manifest['part_a']['funnel_items']:
                self.assertEqual(len(it['prompt_sha256']), 64)
                self.assertIn(it['reuse_source'], ('mv96', 'mv100', 'none'))
                if it['in_mv94_funnel']:
                    self.assertEqual(it['reuse_source'], 'mv96')
                elif it['in_mv100_funnel']:
                    self.assertEqual(it['reuse_source'], 'mv100')
                else:
                    self.assertEqual(it['reuse_source'], 'none')

            # Tight cap triggers deterministic r80 fallback
            cap = max(1, manifest['part_a']['n_funnel_candidates'] - 1)
            manifest_fb = mv103.build_funnel(**_common_kwargs(fx), funnel_max_items=cap, check_parity=True)
            self.assertEqual(manifest_fb['part_a']['funnel_recall_target_used'], 0.80)
            self.assertIs(manifest_fb['part_a']['fallback_triggered'], True)

            # Mutating an overlapping mv100 funnel item's paragraph fails closed on prompt hash mismatch
            m100_path = fx['mv100_dir'] / 'funnel_manifest.json'
            m100 = json.loads(m100_path.read_text(encoding='utf-8'))
            overlap_ids = {it['item_id'] for it in manifest['part_a']['funnel_items']}
            mutated = False
            for it in m100['part_a']['funnel_items']:
                if it['item_id'] in overlap_ids:
                    it['paragraphs'][0][0] = it['paragraphs'][0][0] + ' MUTATED_MV100_SENT'
                    mutated = True
                    break
            self.assertTrue(mutated)
            m100_path.write_text(json.dumps(m100), encoding='utf-8')
            fx['expected_sha256']['mv100']['funnel_manifest.json'] = _sha256_file(m100_path)
            (fx['mv103_out'] / 'funnel_manifest.json').unlink()
            mv103.freeze(**_common_kwargs(fx))
            with self.assertRaises(SystemExit) as ctx:
                mv103.build_funnel(**_common_kwargs(fx), check_parity=True)
            self.assertIn('prompt', str(ctx.exception).lower())

    def test_part_b_decoupled_prompt_strictly_paragraph_only_and_validator(self) -> None:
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
                ['The proposed method improves accuracy across benchmarks.', 'It reduces latency significantly.'],
                ['SENTINEL_PARA_TWO_MUST_NOT_APPEAR.'],
            ],
        }
        prompt = mv103.format_part_b_decoupled_prompt(item)
        self.assertIn('<<<TARGET_PARAGRAPH>>>', prompt)
        self.assertIn('<<</TARGET_PARAGRAPH>>>', prompt)
        self.assertIn('The proposed method improves accuracy across benchmarks.', prompt)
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
            'makes_substantive_claim': True,
            'evidence_support_score': 0,
            'local_evidence_present': False,
            'evidence_count': 0,
            'unsupported': True,
            'reason_code': 'no_local_evidence',
        }
        self.assertEqual(mv103.validate_part_b_decoupled_response(valid), valid)
        valid_hi = {
            'makes_substantive_claim': True,
            'evidence_support_score': 10,
            'local_evidence_present': True,
            'evidence_count': 4,
            'unsupported': False,
            'reason_code': 'grounded',
        }
        self.assertEqual(mv103.validate_part_b_decoupled_response(valid_hi), valid_hi)

        for bad in (
            {**valid, 'evidence_support_score': True},
            {**valid, 'evidence_support_score': -1},
            {**valid, 'evidence_support_score': 11},
            {**valid, 'evidence_count': -1},
            {**valid, 'evidence_count': False},
            {**valid, 'reason_code': 'no_empirical_claim'},
            {**valid, 'makes_substantive_claim': 'yes'},
            {**valid, 'local_evidence_present': 1},
            {**valid, 'unsupported': 0},
        ):
            self.assertIsNone(mv103.validate_part_b_decoupled_response(bad))

    def test_verify_loopback_arm_guard_two_source_reuse_consistency_think_truncation_resume_and_d089(self) -> None:
        self.assertEqual(mv103.MAX_TOKENS_BY_ARM['qwen4_35b'], 16384)
        self.assertEqual(mv103.MAX_TOKENS_BY_ARM['qwen38_27b'], 8192)
        self.assertEqual(mv103.HTTP_TIMEOUT, 600.0)

        # D-089 unload command syntax check and properly escaped regex check
        for arm in mv103.MODEL_ARMS:
            cmd = mv103.build_d089_unload_command(arm)
            syn = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, msg=f'bash -n failed for {arm}: {syn.stderr}')
            base = str(mv103.MODEL_ARM_SPECS[arm]['claim']).removeprefix('llm=')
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
            if '.' in base:
                self.assertIn(r'\.', cmd)

        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv103_fixture(Path(td))
            mv103.freeze(**_common_kwargs(fx))
            manifest = mv103.build_funnel(**_common_kwargs(fx), check_parity=True)

            # Fail-closed GQ_MODEL vs --model-arm guard
            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease-1', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'}, clear=False):
                with self.assertRaises(SystemExit) as ctx:
                    mv103.verify(
                        'qwen4_35b',
                        **_common_kwargs(fx),
                        base_url='http://127.0.0.1:9292',
                        allow_loopback_test=False,
                    )
                self.assertIn('does not match arm', str(ctx.exception))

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
                        'makes_substantive_claim': True,
                        'evidence_support_score': 2,
                        'local_evidence_present': False,
                        'evidence_count': 0,
                        'unsupported': True,
                        'reason_code': 'no_local_evidence',
                    })
                    if not call_seen['think_once'] and call_idx >= 4:
                        call_seen['think_once'] = True
                        text = f'<think>evaluating local support density</think>\n{payload_json}'
                    else:
                        text = payload_json
                    return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}
                payload_json = json.dumps({'misplaced': True, 'score': 4, 'better_paragraph': 1})
                return 200, {'choices': [{'message': {'content': payload_json}, 'finish_reason': 'stop'}]}

            server, url, state = _start_fake_llm_server(_handler)
            try:
                summary = mv103.verify(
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
                self.assertGreater(summary['reused_total_count'], 0)
                self.assertEqual(
                    summary['reused_from_mv96_count'] + summary['reused_from_mv100_count'],
                    summary['reused_total_count'],
                )
                self.assertEqual(summary['reused_total_count'] + summary['fresh_queried_count'], n_funnel)
                self.assertEqual(summary['items_failed'], 0)
                self.assertGreaterEqual(summary['truncated_max_tokens'], 1)
                self.assertGreaterEqual(summary['parse_repairs'], 1)
                expected_http = 3 + summary['fresh_queried_count'] + n_b + 1
                self.assertEqual(len(state['requests']), expected_http)

                # Idempotent resume sends 0 new HTTP requests
                reqs_before = len(state['requests'])
                summary_resume = mv103.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(state['requests']), reqs_before)
                self.assertEqual(summary_resume['requests_sent'], 0)
                self.assertEqual(summary_resume['reused_total_count'], summary['reused_total_count'])
            finally:
                server.shutdown()
                server.server_close()

            # Fail-closed when an item in BOTH MV-96 and MV-100 has inconsistent parsed judgments
            both_ids = {
                it['item_id']
                for it in manifest['part_a']['funnel_items']
                if it['in_mv94_funnel'] and it['in_mv100_funnel']
            }
            self.assertGreater(len(both_ids), 0)
            target_both = next(iter(both_ids))
            j100_path = fx['mv100_dir'] / 'part_a_qwen38_27b.jsonl'
            rows = [json.loads(line) for line in j100_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            for r in rows:
                if r['item_id'] == target_both:
                    r['parsed']['score'] = (int(r['parsed']['score']) + 1) % 6
                    break
            j100_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            fx['expected_sha256']['mv100']['part_a_qwen38_27b.jsonl'] = _sha256_file(j100_path)
            for p in list(fx['mv103_out'].iterdir()):
                p.unlink()
            mv103.freeze(**_common_kwargs(fx))
            mv103.build_funnel(**_common_kwargs(fx), check_parity=True)
            with self.assertRaises(SystemExit) as ctx:
                mv103.verify(
                    'qwen38_27b',
                    **_common_kwargs(fx),
                    base_url='http://127.0.0.1:9292',
                    allow_loopback_test=True,
                )
            self.assertIn('inconsistent', str(ctx.exception).lower())

    def test_evaluate_oof_logistic_parity_bootstrap_and_parity_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv103_fixture(Path(td))
            mv103.freeze(**_common_kwargs(fx))
            manifest = mv103.build_funnel(**_common_kwargs(fx), check_parity=True)

            rng = np.random.default_rng(103999)
            for arm, alias in (('qwen4_35b', 'c0.qwen4-35b-a3b-iq4'), ('qwen38_27b', 'c0.qwen3.8-27b-hq')):
                with (fx['mv103_out'] / f'part_a_{arm}.jsonl').open('w', encoding='utf-8') as jf:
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
                with (fx['mv103_out'] / f'part_b_{arm}.jsonl').open('w', encoding='utf-8') as jf:
                    for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']:
                        is_abl = it.get('condition') == 'ablated'
                        ev_score = 1 if is_abl else 8
                        jf.write(json.dumps({
                            'item_id': it['item_id'],
                            'part': 'B',
                            'model_arm': arm,
                            'status': 'ok',
                            'parsed': {
                                'makes_substantive_claim': True,
                                'evidence_support_score': ev_score,
                                'local_evidence_present': not is_abl,
                                'evidence_count': 0 if is_abl else 3,
                                'unsupported': bool(is_abl),
                                'reason_code': 'no_local_evidence' if is_abl else 'grounded',
                            },
                            'model': alias,
                        }) + '\n')

            res = mv103.evaluate(**_common_kwargs(fx), bootstrap_draws=20, check_parity=True)
            self.assertTrue(res['parity_check']['ok'])
            self.assertLessEqual(res['parity_check']['max_abs_diff'], mv103.PARITY_ATOL)
            self.assertGreater(res['parity_check']['checked_fields'], 80)

            oof_folds = res['part_a_placement']['two_layer_oof_folds']
            for arm_oof in ('two_layer_mv99_qwen4_oof', 'two_layer_mv99_qwen38_oof', 'two_layer_mv99_qwen2m_oof'):
                self.assertEqual(len(oof_folds[arm_oof]['0']['weights']), 4)

            for arm_a in (
                'fast_bge_centred_loo',
                'mv99_mv84_init_modernbert_large',
                'mv99_hybrid_mv84_large_mv97_bge_oof',
                'mv96_bge_funnel_2m_qwen',
                'mv100_mv97_funnel_2m_qwen',
                'two_layer_mv97_qwen2m_oof',
                *mv103.PRIMARY_PLACEMENT_ARMS,
            ):
                self.assertIn(arm_a, res['part_a_placement']['arms'])

            for arm_b in (
                'mv94_gemma_26b',
                'mv96_generic_qwen4_35b',
                'mv96_generic_qwen38_27b',
                'grounded_qwen4_35b',
                'grounded_qwen38_27b',
                'grounded_2m_qwen',
                *mv103.PRIMARY_PART_B_ARMS,
            ):
                self.assertIn(arm_b, res['part_b_unsupported']['arms'])

            for arm_dec in mv103.PRIMARY_PART_B_ARMS:
                b1 = res['part_b_unsupported']['arms'][arm_dec]['b1_unperturbed']
                self.assertIn('unsupported_binary', b1)
                self.assertIn('score_ge_07', b1)
                self.assertIn('score_ge_08', b1)

            tele = res['part_b_unsupported']['decoupled_grounding_telemetry']
            for arm in mv103.MODEL_ARMS:
                for split in ('b1_unperturbed', 'b2_intact', 'b2_ablated'):
                    for key in (
                        'makes_substantive_claim_rate',
                        'local_evidence_present_rate',
                        'mean_evidence_support_score',
                        'mean_evidence_count',
                    ):
                        self.assertIn(key, tele[arm][split])

            self.assertEqual(set(res['verdicts']), {
                'mv99_funnel_placement_verdict',
                'decoupled_grounding_ablation_verdict',
                'decoupled_grounding_unsupported_verdict',
            })

            # Tampering mv99/results.json after re-freeze fails parity check
            r99_path = fx['mv99_dir'] / 'results.json'
            r99 = json.loads(r99_path.read_text(encoding='utf-8'))
            r99['arms']['hybrid_mv84_large_mv97_bge_oof']['pr_auc']['figure'] += 0.05
            r99_path.write_text(json.dumps(r99), encoding='utf-8')
            fx['expected_sha256']['mv99']['results.json'] = _sha256_file(r99_path)
            saved_files = {
                name: (fx['mv103_out'] / name).read_bytes()
                for name in (
                    'funnel_manifest.json',
                    'part_a_qwen4_35b.jsonl',
                    'part_b_qwen4_35b.jsonl',
                    'part_a_qwen38_27b.jsonl',
                    'part_b_qwen38_27b.jsonl',
                )
            }
            for p in list(fx['mv103_out'].iterdir()):
                p.unlink()
            new_frz = mv103.freeze(**_common_kwargs(fx))
            new_frz_sha = _sha256_file(fx['mv103_out'] / 'freeze.json')
            for name, raw in saved_files.items():
                if name == 'funnel_manifest.json':
                    obj = json.loads(raw.decode('utf-8'))
                    obj['freeze_sha256'] = new_frz_sha
                    (fx['mv103_out'] / name).write_text(json.dumps(obj), encoding='utf-8')
                else:
                    (fx['mv103_out'] / name).write_bytes(raw)
            self.assertIsNotNone(new_frz)
            with self.assertRaises(SystemExit) as ctx:
                mv103.evaluate(**_common_kwargs(fx), bootstrap_draws=10, check_parity=True)
            self.assertIn('parity', str(ctx.exception).lower())

    def test_evaluate_verdicts_all_three_axes_exhaustive_and_nan_none_bool_safety(self) -> None:
        def _mk_a_arm(p50, r50, ff50) -> dict:
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _mk_diff_a(d_pr_lo, d_r1_lo) -> dict:
            return {
                'delta_pr_auc': {'ci_lo': d_pr_lo},
                'delta_recall_at_1ff': {'ci_lo': d_r1_lo},
            }

        def _mk_b_arm(d_flag_lo, auc, auc_lo, bin_fpd, sc07_fpd) -> dict:
            return {
                'b1_unperturbed': {
                    'unsupported_binary': {'flags_per_doc': {'mean': bin_fpd}},
                    'score_ge_07': {'flags_per_doc': {'mean': sc07_fpd}},
                },
                'b2_ablation': {
                    'delta_flag_rate': {'ci_lo': d_flag_lo},
                    'ablation_roc_auc': {'figure': auc, 'ci_lo': auc_lo},
                },
            }

        def _base_inputs():
            part_a = {
                'arms': {arm: _mk_a_arm(0.40, 0.50, 2.0) for arm in mv103.PRIMARY_PLACEMENT_ARMS},
                'paired_diffs_vs_mv100_two_layer': {
                    f'{arm}_minus_two_layer_mv97_qwen2m_oof': _mk_diff_a(-0.01, -0.01)
                    for arm in mv103.PRIMARY_PLACEMENT_ARMS
                },
                'paired_diffs_vs_mv99_hybrid': {
                    f'{arm}_minus_mv99_hybrid_mv84_large_mv97_bge_oof': _mk_diff_a(-0.01, -0.01)
                    for arm in mv103.PRIMARY_PLACEMENT_ARMS
                },
            }
            part_b = {
                'arms': {arm: _mk_b_arm(-0.05, 0.55, 0.45, 20.0, 15.0) for arm in mv103.PRIMARY_PART_B_ARMS},
                'paired_diffs_vs_baselines': {
                    f'{arm}_minus_{base}': {'delta_ablation_roc_auc': {'ci_lo': -0.02}}
                    for arm in mv103.PRIMARY_PART_B_ARMS
                    for base in mv103.PART_B_IMPROVE_BASELINES
                },
            }
            return part_a, part_b

        # Case 1: null / unverified ablation blocks unsupported rescue even with low flags_per_doc
        pa, pb = _base_inputs()
        pb['arms']['decoupled_claim_gated_qwen4']['b1_unperturbed']['unsupported_binary']['flags_per_doc']['mean'] = 2.0
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv99_funnel_placement_verdict'], 'no_gain_over_mv100_or_mv99')
        self.assertEqual(v['decoupled_grounding_ablation_verdict'], 'ablation_signal_weak_or_null')
        self.assertEqual(v['decoupled_grounding_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # Case 2: beating only MV-100 (not MV-99) stays no_gain_over_mv100_or_mv99
        pa, pb = _base_inputs()
        pa['paired_diffs_vs_mv100_two_layer']['two_layer_mv99_qwen2m_oof_minus_two_layer_mv97_qwen2m_oof'] = _mk_diff_a(0.04, -0.01)
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv99_funnel_placement_verdict'], 'no_gain_over_mv100_or_mv99')

        # Case 3: beating BOTH MV-100 and MV-99 (via delta_pr_auc or delta_recall_at_1ff) -> beats_mv100_and_mv99_below_g05_bar
        pa, pb = _base_inputs()
        pa['paired_diffs_vs_mv100_two_layer']['two_layer_mv99_qwen2m_oof_minus_two_layer_mv97_qwen2m_oof'] = _mk_diff_a(0.03, -0.01)
        pa['paired_diffs_vs_mv99_hybrid']['two_layer_mv99_qwen2m_oof_minus_mv99_hybrid_mv84_large_mv97_bge_oof'] = _mk_diff_a(-0.01, 0.02)
        # Part B improved below bar requires delta_flag_rate.ci_lo > 0 AND beating BOTH mv94_gemma_26b & grounded_qwen4_35b
        pb['arms']['decoupled_evidence_absence_2m_qwen'] = _mk_b_arm(0.05, 0.62, 0.54, 14.0, 12.0)
        for base in mv103.PART_B_IMPROVE_BASELINES:
            pb['paired_diffs_vs_baselines'][f'decoupled_evidence_absence_2m_qwen_minus_{base}'] = {
                'delta_ablation_roc_auc': {'ci_lo': 0.02},
            }
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv99_funnel_placement_verdict'], 'beats_mv100_and_mv99_below_g05_bar')
        self.assertEqual(v['decoupled_grounding_ablation_verdict'], 'ablation_improved_below_bar')
        self.assertEqual(v['decoupled_grounding_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # Case 4: same-arm ablation gating: arm A passes ablation (high volume), arm B fails ablation (low volume) -> unrescued!
        pa, pb = _base_inputs()
        pb['arms']['decoupled_evidence_absence_qwen4'] = _mk_b_arm(0.15, 0.72, 0.61, 15.0, 12.0)
        pb['arms']['decoupled_claim_gated_qwen4'] = _mk_b_arm(-0.01, 0.55, 0.45, 3.0, 2.0)
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['decoupled_grounding_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v['decoupled_grounding_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')

        # Case 5: rescues G-05 bar + score >= 0.7 gating rescues unsupported on same verified arm
        pa, pb = _base_inputs()
        pa['arms']['mv103_mv99_funnel_2m_qwen'] = _mk_a_arm(0.75, 0.55, 0.8)
        pb['arms']['decoupled_claim_gated_2m_qwen'] = _mk_b_arm(0.18, 0.74, 0.63, 13.0, 8.2)
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv99_funnel_placement_verdict'], 'rescues_placement_to_g05_bar')
        self.assertEqual(v['decoupled_grounding_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v['decoupled_grounding_unsupported_verdict'], 'score_gating_reduces_to_actionable_bar')

        # Case 6: verified ablation + binary unsupported <= 10.0 -> reduces_unsupported_to_actionable_bar
        pa, pb = _base_inputs()
        pb['arms']['decoupled_claim_gated_qwen38'] = _mk_b_arm(0.20, 0.80, 0.68, 6.5, 4.0)
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['decoupled_grounding_ablation_verdict'], 'ablation_signal_verified')
        self.assertEqual(v['decoupled_grounding_unsupported_verdict'], 'reduces_unsupported_to_actionable_bar')

        # Case 7: None / NaN / inf / bool safety (must never crash or silently pass)
        pa, pb = _base_inputs()
        pa['arms']['mv103_mv99_funnel_qwen4'] = _mk_a_arm(True, True, False)
        pa['arms']['mv103_mv99_funnel_qwen38'] = _mk_a_arm(float('nan'), None, float('inf'))
        pb['arms']['decoupled_claim_gated_qwen4'] = _mk_b_arm(True, True, True, False, False)
        pb['arms']['decoupled_claim_gated_qwen38'] = _mk_b_arm(float('nan'), None, float('inf'), None, float('nan'))
        v = mv103.evaluate_verdicts(pa, pb)
        self.assertEqual(v['mv99_funnel_placement_verdict'], 'no_gain_over_mv100_or_mv99')
        self.assertEqual(v['decoupled_grounding_ablation_verdict'], 'ablation_signal_weak_or_null')
        self.assertEqual(v['decoupled_grounding_unsupported_verdict'], 'unsupported_unrescued_or_insensitive')


if __name__ == '__main__':
    unittest.main()
