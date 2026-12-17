"""Tests for MV-108 Step 1: D-112 Two-Layer Zero-Truncation MV-102 Placement Funnel -> Strong Local LLM Verifier."""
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
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_mv99_long_context_multiseed_misplacement as mv102
from experiments import d112_mv102_zero_trunc_funnel_placement as mv108
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_mv99_funnel_and_decoupled_grounding import _build_synthetic_mv103_fixture


def _build_synthetic_mv108_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    seed: int = 108901,
) -> dict:
    """Build synthetic upstream fixture (37 pinned files) for MV-108 tests."""
    mv108_out = root / 'mv108-r313'
    record_path = root / 'mv108_prereg.json'

    if opaque_bytes_for_blindness:
        dirs = {
            'mv84': root / 'mv84-r313',
            'mv91': root / 'mv91-r313',
            'mv94': root / 'mv94-r313',
            'mv96': root / 'mv96-r313',
            'mv97': root / 'mv97-r313',
            'mv99': root / 'mv99-r313',
            'mv100': root / 'mv100-r313',
            'mv102': root / 'mv102-r313',
            'mv103': root / 'mv103-r313',
            'v3_units': root / 'epistemic-corpus-v3' / 'units',
            'v3_vectors': root / 'epistemic-dims' / 'v3-vectors',
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        file_groups = {
            'mv84': mv108.MV84_PINNED_FILES,
            'mv91': ('results.json',),
            'mv94': mv108.MV94_PINNED_FILES,
            'mv96': mv108.MV96_PINNED_FILES,
            'mv97': mv108.MV97_PINNED_FILES,
            'mv99': mv108.MV99_PINNED_FILES,
            'mv100': mv108.MV100_PINNED_FILES,
            'mv102': mv108.MV102_PINNED_FILES,
            'mv103': mv108.MV103_PINNED_FILES,
            'v3_units': ('units-sentence.jsonl',),
            'v3_vectors': mv108.V3_VECTORS_PINNED_FILES,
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
            'mv94_dir': dirs['mv94'],
            'mv96_dir': dirs['mv96'],
            'mv97_dir': dirs['mv97'],
            'mv99_dir': dirs['mv99'],
            'mv100_dir': dirs['mv100'],
            'mv102_dir': dirs['mv102'],
            'mv103_dir': dirs['mv103'],
            'units_path': dirs['v3_units'] / 'units-sentence.jsonl',
            'vectors_dir': dirs['v3_vectors'],
            'mv108_out': mv108_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    # Build full runnable MV-84..MV-100 + MV-99 stack via MV-103 fixture helper
    fx103 = _build_synthetic_mv103_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        seed=seed,
    )
    mv84_dir = fx103['mv84_dir']
    mv91_results_path = fx103['mv91_results_path']
    mv93_results_path = fx103['mv93_results_path']
    mv94_dir = fx103['mv94_dir']
    mv96_dir = fx103['mv96_dir']
    mv97_dir = fx103['mv97_dir']
    mv99_dir = fx103['mv99_dir']
    mv100_dir = fx103['mv100_dir']
    mv103_dir = fx103['mv103_out']
    units_path = fx103['units_path']
    vectors_dir = fx103['vectors_dir']
    manifest94 = fx103['manifest94']

    # Run synthetic MV-103 freeze + build_funnel + populate MV-103 journals (reusing MV-96/MV-100 on overlap) + evaluate
    mv103_kw = dict(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        mv100_dir=mv100_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        out=mv103_dir,
        record_path=fx103['record_path'],
        expected_sha256=fx103['expected_sha256'],
    )
    mv103.freeze(**mv103_kw)
    manifest103 = mv103.build_funnel(**mv103_kw, check_parity=True)

    rng103 = np.random.default_rng(seed + 103)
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
        mv100_rows = {
            r['item_id']: r['parsed']
            for r in (
                json.loads(line)
                for line in (mv100_dir / f'part_a_{arm}.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            )
            if r.get('status') == 'ok'
        }
        with (mv103_dir / f'part_a_{arm}.jsonl').open('w', encoding='utf-8') as jf:
            for it in manifest103['part_a']['funnel_items']:
                iid = it['item_id']
                if iid in mv96_rows:
                    parsed = mv96_rows[iid]
                    reused_from = 'mv96'
                elif iid in mv100_rows:
                    parsed = mv100_rows[iid]
                    reused_from = 'mv100'
                else:
                    is_pos = it['y'] == 1
                    sc = 5 if is_pos else int(rng103.integers(0, 3))
                    parsed = {
                        'misplaced': sc >= 4,
                        'score': sc,
                        'better_paragraph': it['true_home_paragraph'] if (sc >= 4 and is_pos) else None,
                    }
                    reused_from = None
                jf.write(json.dumps({
                    'item_id': iid,
                    'part': 'A',
                    'model_arm': arm,
                    'status': 'ok',
                    'reused_from': reused_from,
                    'parsed': parsed,
                    'model': alias,
                }) + '\n')
        with (mv103_dir / f'part_b_{arm}.jsonl').open('w', encoding='utf-8') as jf:
            for it in manifest103['part_b']['b1_items'] + manifest103['part_b']['b2_items']:
                is_abl = it.get('condition') == 'ablated'
                jf.write(json.dumps({
                    'item_id': it['item_id'],
                    'part': 'B',
                    'model_arm': arm,
                    'status': 'ok',
                    'parsed': {
                        'makes_substantive_claim': True,
                        'evidence_support_score': 2 if is_abl else 8,
                        'local_evidence_present': not is_abl,
                        'evidence_count': 0 if is_abl else 3,
                        'unsupported': bool(is_abl),
                        'reason_code': 'no_local_evidence' if is_abl else 'grounded',
                    },
                    'model': alias,
                }) + '\n')

    mv103_res = mv103.evaluate(**mv103_kw, bootstrap_draws=10, check_parity=True)

    # Create synthetic MV-102 freeze.json, oof_predictions.npz (with >2048 mask!), and results.json
    mv102_dir = root / 'mv102-r313'
    mv102_dir.mkdir(parents=True, exist_ok=True)
    pa_meta = manifest94['part_a']['all_items_meta']
    bge = np.asarray([m['bge_centred_loo'] for m in pa_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_meta]
    all_docs = list(manifest94['all_docs'])
    fold_of_doc = {k: int(v) for k, v in manifest94['fold_of_doc'].items()}

    with np.load(mv97_dir / 'oof_predictions.npz', allow_pickle=False) as npz97:
        mv97_logits = np.asarray(npz97['logits'], dtype=np.float64)

    rng102 = np.random.default_rng(seed + 102)
    # Mark ~35% of items as >2048-token sections (by section/doc pattern so both pos and neg exist in both strata)
    exceeded_2048 = np.asarray([(i % 3 == 0) for i in range(len(pa_meta))], dtype=bool)
    # Ensure at least 2 positives and 2 negatives in exceeded_2048 and within_2048
    pos_indices = np.flatnonzero(y_a == 1)
    exceeded_2048[pos_indices[: max(2, len(pos_indices) // 3)]] = True
    exceeded_2048[pos_indices[max(2, len(pos_indices) // 3):]] = False
    n_windows = np.where(exceeded_2048, 2, 1).astype(np.int32)

    seed_logits = np.stack(
        [
            np.where(y_a == 1, 3.0, -1.9) + rng102.normal(0.0, 0.55, size=len(y_a))
            for _ in range(mv102.N_SEEDS)
        ],
        axis=0,
    )
    ens_logits = seed_logits.mean(axis=0)
    seed_probs = 1.0 / (1.0 + np.exp(-seed_logits))
    ens_probs = 1.0 / (1.0 + np.exp(-ens_logits))

    np.savez(
        mv102_dir / 'oof_predictions.npz',
        item_ids=np.asarray([m['item_id'] for m in pa_meta]),
        seed_ids=np.asarray(mv102.MV84_INIT_SEEDS, dtype=np.int64),
        seed_logits=seed_logits,
        seed_probs=seed_probs,
        logits=ens_logits,
        probs=ens_probs,
        y=y_a,
        folds=folds_a,
        bge_centred_loo=bge,
        doc_ids=np.asarray(docs_a),
        eval_section_n_windows=n_windows,
        eval_section_exceeded_2048=exceeded_2048,
    )
    hybrid_mv102_oof, _ = mv99._fit_oof_logistic(
        [bge, mv97_logits, ens_logits],
        y_a,
        folds_a,
        n_folds=slow.N_FOLDS,
        arm_name='hybrid_mv102_mv97_bge_oof',
    )
    mv102_arms = {
        'fast_bge_centred_loo': rescue.evaluate_oof_operational_metrics_safe(
            bge, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv102.BOOT_SEED,
        ),
        'mv102_longctx_large_ens3': rescue.evaluate_oof_operational_metrics_safe(
            ens_logits, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv102.BOOT_SEED,
        ),
        'hybrid_mv102_mv97_bge_oof': rescue.evaluate_oof_operational_metrics_safe(
            hybrid_mv102_oof, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=slow.N_FOLDS, bootstrap_draws=10, bootstrap_seed=mv102.BOOT_SEED,
        ),
    }
    _write_json(mv102_dir / 'freeze.json', {'row': 'MV-102', 'gate': mv102.GATE, 'step2_run': False})
    _write_json(mv102_dir / 'results.json', {'row': 'MV-102', 'gate': mv102.GATE, 'arms': mv102_arms})

    expected_sha256 = {
        'mv84': {name: _sha256_file(mv84_dir / name) for name in mv108.MV84_PINNED_FILES},
        'mv91': {'results.json': _sha256_file(mv91_results_path)},
        'mv94': {name: _sha256_file(mv94_dir / name) for name in mv108.MV94_PINNED_FILES},
        'mv96': {name: _sha256_file(mv96_dir / name) for name in mv108.MV96_PINNED_FILES},
        'mv97': {name: _sha256_file(mv97_dir / name) for name in mv108.MV97_PINNED_FILES},
        'mv99': {name: _sha256_file(mv99_dir / name) for name in mv108.MV99_PINNED_FILES},
        'mv100': {name: _sha256_file(mv100_dir / name) for name in mv108.MV100_PINNED_FILES},
        'mv102': {name: _sha256_file(mv102_dir / name) for name in mv108.MV102_PINNED_FILES},
        'mv103': {name: _sha256_file(mv103_dir / name) for name in mv108.MV103_PINNED_FILES},
        'v3_units': {'units-sentence.jsonl': _sha256_file(units_path)},
        'v3_vectors': {name: _sha256_file(vectors_dir / name) for name in mv108.V3_VECTORS_PINNED_FILES},
    }
    return {
        'mv84_dir': mv84_dir,
        'mv91_results_path': mv91_results_path,
        'mv94_dir': mv94_dir,
        'mv96_dir': mv96_dir,
        'mv97_dir': mv97_dir,
        'mv99_dir': mv99_dir,
        'mv100_dir': mv100_dir,
        'mv102_dir': mv102_dir,
        'mv103_dir': mv103_dir,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'mv108_out': mv108_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'manifest94': manifest94,
        'manifest103': manifest103,
        'mv103_results': mv103_res,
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
        mv94_dir=fx['mv94_dir'],
        mv96_dir=fx['mv96_dir'],
        mv97_dir=fx['mv97_dir'],
        mv99_dir=fx['mv99_dir'],
        mv100_dir=fx['mv100_dir'],
        mv102_dir=fx['mv102_dir'],
        mv103_dir=fx['mv103_dir'],
        units_path=fx['units_path'],
        vectors_dir=fx['vectors_dir'],
        out=fx['mv108_out'],
        record_path=fx['record_path'],
        expected_sha256=fx['expected_sha256'],
    )


class TestMV108ZeroTruncFunnelPlacement(unittest.TestCase):
    def test_step1_blindness_hashes_37_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv108_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv108.freeze(**_common_kwargs(fx))
                ver = mv108.verify_freeze(**_common_kwargs(fx))

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in fx['mv108_out'].iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 37)

            # Extra Step-2 file rejected unless allow_step2_outputs=True
            (fx['mv108_out'] / 'funnel_manifest.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv108.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=False)
            ver2 = mv108.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)
            self.assertTrue(ver2['ok'])
            (fx['mv108_out'] / 'funnel_manifest.json').unlink()

            # Tampering any upstream byte fails closed
            (fx['mv102_dir'] / 'oof_predictions.npz').write_bytes(b'TAMPERED_MV102')
            with self.assertRaises(SystemExit):
                mv108.verify_freeze(**_common_kwargs(fx))

    def test_build_funnel_3tier_fallback_3source_provenance_and_prompt_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv108_fixture(Path(td))
            mv108.freeze(**_common_kwargs(fx))

            manifest = mv108.build_funnel(**_common_kwargs(fx), check_parity=True)
            pa = manifest['part_a']
            self.assertEqual(pa['funnel_recall_target_used'], 0.85)
            self.assertIs(pa['fallback_triggered'], False)
            self.assertEqual(pa['fallback_tier'], 0)
            self.assertTrue(manifest['build_parity_check']['ok'])
            self.assertGreater(pa['n_funnel_candidates'], 0)
            self.assertEqual(
                pa['n_reusable_total'] + pa['n_delta_new_candidates'],
                pa['n_funnel_candidates'],
            )
            self.assertEqual(
                pa['n_reused_from_mv96'] + pa['n_reused_from_mv100_only'] + pa['n_reused_from_mv103_only'],
                pa['n_reusable_total'],
            )
            for it in pa['funnel_items']:
                self.assertEqual(len(it['prompt_sha256']), 64)
                self.assertIn(it['reuse_source'], ('mv96', 'mv100', 'mv103', 'none'))
                if it['in_mv94_funnel']:
                    self.assertEqual(it['reuse_source'], 'mv96')
                elif it['in_mv100_funnel']:
                    self.assertEqual(it['reuse_source'], 'mv100')
                elif it['in_mv103_funnel']:
                    self.assertEqual(it['reuse_source'], 'mv103')
                else:
                    self.assertEqual(it['reuse_source'], 'none')

            # Test 3-tier deterministic fallback (r85 -> r80 -> r75)
            scores_3t = np.linspace(0.0, 1.0, 100)
            y_3t = np.zeros(100, dtype=np.int8)
            y_3t[::5] = 1  # 20 positives
            folds_3t = np.arange(100) % 5
            mask_r85, _, rec_85, fb_85, tier_85 = mv108._select_oof_funnel_3tier(
                scores_3t, y_3t, folds_3t, n_folds=5, funnel_max_items=200,
            )
            self.assertEqual(rec_85, 0.85)
            self.assertFalse(fb_85)
            self.assertEqual(tier_85, 0)
            n_r85 = sum(mask_r85)

            mask_r80, _, rec_80, fb_80, tier_80 = mv108._select_oof_funnel_3tier(
                scores_3t, y_3t, folds_3t, n_folds=5, funnel_max_items=n_r85 - 1,
            )
            self.assertEqual(rec_80, 0.80)
            self.assertTrue(fb_80)
            self.assertEqual(tier_80, 1)
            n_r80 = sum(mask_r80)

            _, _, rec_75, fb_75, tier_75 = mv108._select_oof_funnel_3tier(
                scores_3t, y_3t, folds_3t, n_folds=5, funnel_max_items=max(1, n_r80 - 1),
            )
            self.assertEqual(rec_75, 0.75)
            self.assertTrue(fb_75)
            self.assertEqual(tier_75, 2)

            # Mutating an overlapping mv103 funnel item's paragraph fails closed on prompt hash mismatch
            m103_path = fx['mv103_dir'] / 'funnel_manifest.json'
            m103 = json.loads(m103_path.read_text(encoding='utf-8'))
            overlap_ids = {it['item_id'] for it in pa['funnel_items']}
            mutated = False
            for it in m103['part_a']['funnel_items']:
                if it['item_id'] in overlap_ids:
                    it['paragraphs'][0][0] = it['paragraphs'][0][0] + ' MUTATED_MV103_SENT'
                    mutated = True
                    break
            self.assertTrue(mutated)
            m103_path.write_text(json.dumps(m103), encoding='utf-8')
            fx['expected_sha256']['mv103']['funnel_manifest.json'] = _sha256_file(m103_path)
            (fx['mv108_out'] / 'funnel_manifest.json').unlink()
            mv108.freeze(**_common_kwargs(fx))
            with self.assertRaises(SystemExit) as ctx:
                mv108.build_funnel(**_common_kwargs(fx), check_parity=True)
            self.assertIn('prompt', str(ctx.exception).lower())

    def test_verify_loopback_3source_reuse_gq_guard_resume_and_d089_unload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv108_fixture(Path(td))
            mv108.freeze(**_common_kwargs(fx))
            manifest = mv108.build_funnel(**_common_kwargs(fx), check_parity=True)

            def _handler(req_idx: int, body: dict):
                text = json.dumps({'misplaced': True, 'score': 4, 'better_paragraph': 1})
                if req_idx == 1:
                    text = '<think>internal reasoning</think>\n' + text
                return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}

            server, url, state = _start_fake_llm_server(_handler)
            try:
                # Strict runtime guard rejects missing GQ_LEASE_ID / mismatched GQ_MODEL when allow_loopback_test=False
                with mock.patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(SystemExit):
                        mv108.verify('qwen4_35b', **_common_kwargs(fx), base_url=url, allow_loopback_test=False)
                with mock.patch.dict(
                    os.environ,
                    {'GQ_LEASE_ID': 'lease123', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'},
                    clear=True,
                ):
                    with self.assertRaises(SystemExit):
                        mv108.verify('qwen4_35b', **_common_kwargs(fx), base_url=url, allow_loopback_test=False)

                # Valid loopback verify for qwen4_35b
                s1 = mv108.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(s1['total_funnel_items'], manifest['part_a']['n_funnel_candidates'])
                self.assertEqual(s1['reused_total_count'], manifest['part_a']['n_reusable_total'])
                self.assertEqual(s1['fresh_queried_count'], manifest['part_a']['n_delta_new_candidates'])
                self.assertEqual(s1['items_failed'], 0)
                expected_reqs = (2 + s1['fresh_queried_count']) if s1['fresh_queried_count'] > 0 else 0
                self.assertEqual(s1['requests_sent'], expected_reqs)
                if expected_reqs > 0:
                    self.assertEqual(state['requests'][0]['body']['max_tokens'], 16384)
                    self.assertEqual(state['requests'][0]['body']['temperature'], 0.0)

                # Resume run sends ZERO additional requests
                req_before = len(state['requests'])
                s2 = mv108.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(state['requests']), req_before)
                self.assertEqual(s2['requests_sent'], 0)
                self.assertEqual(s2['items_skipped_resume'], s1['fresh_queried_count'])

                # Verify qwen38_27b as well
                s38 = mv108.verify(
                    'qwen38_27b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c2.qwen3.8-27b-hq',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(s38['max_tokens'], 8192)
                self.assertEqual(s38['items_failed'], 0)
            finally:
                server.shutdown()
                server.server_close()

            # Cross-source inconsistency between MV-96 and MV-103 fails closed
            pa103_path = fx['mv103_dir'] / 'part_a_qwen4_35b.jsonl'
            rows103 = [json.loads(ln) for ln in pa103_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
            overlap_mv94_ids = {
                it['item_id']
                for it in manifest['part_a']['funnel_items']
                if it['in_mv94_funnel'] and it['in_mv103_funnel']
            }
            if overlap_mv94_ids:
                target_iid = sorted(overlap_mv94_ids)[0]
                for r in rows103:
                    if r['item_id'] == target_iid:
                        r['parsed']['score'] = (int(r['parsed']['score']) + 1) % 6
                        break
                pa103_path.write_text('\n'.join(json.dumps(r) for r in rows103) + '\n', encoding='utf-8')
                fx['expected_sha256']['mv103']['part_a_qwen4_35b.jsonl'] = _sha256_file(pa103_path)
                (fx['mv108_out'] / 'part_a_qwen4_35b.jsonl').unlink()
                (fx['mv108_out'] / 'funnel_manifest.json').unlink()
                (fx['mv108_out'] / 'verify_summary_qwen4_35b.json').unlink()
                (fx['mv108_out'] / 'part_a_qwen38_27b.jsonl').unlink()
                (fx['mv108_out'] / 'verify_summary_qwen38_27b.json').unlink()
                mv108.freeze(**_common_kwargs(fx))
                mv108.build_funnel(**_common_kwargs(fx), check_parity=False)
                with self.assertRaises(SystemExit) as ctx:
                    mv108.verify('qwen4_35b', **_common_kwargs(fx), base_url='http://127.0.0.1:9', allow_loopback_test=True)
                self.assertIn('inconsistent', str(ctx.exception).lower())

            # D-089 unload commands pass bash -n and properly escape dots in qwen3.8-27b-hq
            for arm in mv108.MODEL_ARMS:
                cmd = mv108.build_d089_unload_command(arm, out=fx['mv108_out'])
                self.assertIn('MV-108', cmd)
                self.assertIn('/api/models/unload/', cmd)
                proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
            cmd38 = mv108.build_d089_unload_command('qwen38_27b', out=fx['mv108_out'])
            self.assertIn(r'qwen3\.8-27b-hq', cmd38)

    def test_synthetic_evaluate_parity_stratified_2048_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv108_fixture(Path(td))
            mv108.freeze(**_common_kwargs(fx))
            mv108.build_funnel(**_common_kwargs(fx), check_parity=True)

            def _handler(_idx: int, _body: dict):
                text = json.dumps({'misplaced': True, 'score': 5, 'better_paragraph': 1})
                return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}

            server, url, _ = _start_fake_llm_server(_handler)
            try:
                for arm in mv108.MODEL_ARMS:
                    mv108.verify(arm, **_common_kwargs(fx), base_url=url, allow_loopback_test=True, backoff_base=0.0)
            finally:
                server.shutdown()
                server.server_close()

            res = mv108.evaluate(**_common_kwargs(fx), bootstrap_draws=10, check_parity=True)
            self.assertTrue(res['parity_check']['ok'])
            self.assertGreater(res['parity_check']['checked_fields'], 0)
            self.assertLessEqual(res['parity_check']['max_abs_diff'], mv108.PARITY_ATOL)

            pa = res['part_a_placement']
            for arm in mv108.PRIMARY_PLACEMENT_ARMS:
                self.assertIn(arm, pa['arms'])
                self.assertIn(f'{arm}_minus_hybrid_mv102_mv97_bge_oof', pa['paired_diffs_vs_mv102_hybrid'])
                self.assertIn(f'{arm}_minus_mv103_mv99_funnel_2m_qwen', pa['paired_diffs_vs_mv103_funnel'])
                self.assertIn(f'{arm}_minus_two_layer_mv99_qwen2m_oof', pa['paired_diffs_vs_mv103_two_layer'])
            self.assertIn(
                'two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen',
                pa['paired_diffs_two_layer_vs_funnel_only'],
            )

            strat = pa['stratified_2048_diagnostic']
            self.assertIn('exceeded_2048', strat)
            self.assertIn('within_2048', strat)
            self.assertFalse(strat['exceeded_2048']['empty_or_single_class'])
            self.assertFalse(strat['within_2048']['empty_or_single_class'])
            for arm in mv108.PRIMARY_PLACEMENT_ARMS:
                self.assertIn(arm, strat['exceeded_2048']['arms'])
                self.assertIn(
                    f'{arm}_minus_two_layer_mv99_qwen2m_oof',
                    strat['exceeded_2048']['paired_diffs_vs_mv103_two_layer'],
                )

            v = res['verdicts']
            self.assertIn(
                v['mv108_placement_g05_verdict'],
                ('rescues_placement_to_g05_bar', 'beats_mv103_below_g05_bar', 'no_gain_over_mv103'),
            )
            self.assertIn(
                v['mv108_longctx_funnel_gain_verdict'],
                ('longctx_funnel_lifts_long_sections', 'longctx_funnel_neutral_or_mixed'),
            )
            self.assertIn(
                v['mv108_two_layer_vs_funnel_only_verdict'],
                ('two_layer_beats_funnel_only', 'funnel_only_matches_or_beats_two_layer'),
            )

    def test_evaluate_verdicts_all_3_axes_and_non_finite_bool_safety(self) -> None:
        def _arm(p50=0.50, r50=0.50, ff50=2.0):
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _diff(pr_lo=-0.01, r1_lo=-0.01):
            return {
                'delta_pr_auc': {'ci_lo': pr_lo},
                'delta_recall_at_1ff': {'ci_lo': r1_lo},
            }

        def _make_part_a(
            *,
            arm_override: dict | None = None,
            diff_mv103_override: dict | None = None,
            strat_diff_override: dict | None = None,
            tl_vs_fun_override: dict | None = None,
            strat_empty: bool = False,
        ) -> dict:
            arms = {a: _arm() for a in mv108.PRIMARY_PLACEMENT_ARMS}
            if arm_override:
                arms.update(arm_override)
            diffs_mv103 = {f'{a}_minus_two_layer_mv99_qwen2m_oof': _diff() for a in mv108.PRIMARY_PLACEMENT_ARMS}
            if diff_mv103_override:
                diffs_mv103.update(diff_mv103_override)
            strat_diffs = {f'{a}_minus_two_layer_mv99_qwen2m_oof': {'delta_pr_auc': {'ci_lo': -0.02}} for a in mv108.PRIMARY_PLACEMENT_ARMS}
            if strat_diff_override:
                strat_diffs.update(strat_diff_override)
            tl_vs_fun = {
                'two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen': {'delta_pr_auc': {'ci_lo': -0.01}},
            }
            if tl_vs_fun_override:
                tl_vs_fun.update(tl_vs_fun_override)
            return {
                'arms': arms,
                'paired_diffs_vs_mv103_two_layer': diffs_mv103,
                'paired_diffs_two_layer_vs_funnel_only': tl_vs_fun,
                'stratified_2048_diagnostic': {
                    'exceeded_2048': {
                        'empty_or_single_class': strat_empty,
                        'paired_diffs_vs_mv103_two_layer': {} if strat_empty else strat_diffs,
                    },
                },
            }

        # 1. All negative / neutral
        v0 = mv108.evaluate_verdicts(_make_part_a())
        self.assertEqual(v0['mv108_placement_g05_verdict'], 'no_gain_over_mv103')
        self.assertEqual(v0['mv108_longctx_funnel_gain_verdict'], 'longctx_funnel_neutral_or_mixed')
        self.assertEqual(v0['mv108_two_layer_vs_funnel_only_verdict'], 'funnel_only_matches_or_beats_two_layer')

        # 2. Beats MV-103 below G-05 bar, lifts >2048, two-layer beats funnel-only
        v1 = mv108.evaluate_verdicts(_make_part_a(
            diff_mv103_override={'two_layer_mv102_qwen2m_oof_minus_two_layer_mv99_qwen2m_oof': _diff(pr_lo=0.02)},
            strat_diff_override={'two_layer_mv102_qwen2m_oof_minus_two_layer_mv99_qwen2m_oof': {'delta_pr_auc': {'ci_lo': 0.03}}},
            tl_vs_fun_override={'two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen': {'delta_pr_auc': {'ci_lo': 0.01}}},
        ))
        self.assertEqual(v1['mv108_placement_g05_verdict'], 'beats_mv103_below_g05_bar')
        self.assertEqual(v1['mv108_longctx_funnel_gain_verdict'], 'longctx_funnel_lifts_long_sections')
        self.assertEqual(v1['mv108_two_layer_vs_funnel_only_verdict'], 'two_layer_beats_funnel_only')

        # 3. Rescues placement to G-05 bar
        v2 = mv108.evaluate_verdicts(_make_part_a(
            arm_override={'mv108_mv102_funnel_2m_qwen': _arm(p50=0.75, r50=0.52, ff50=0.95)},
        ))
        self.assertEqual(v2['mv108_placement_g05_verdict'], 'rescues_placement_to_g05_bar')

        # 4. Fail-closed on None / NaN / inf / -inf / bool (True must NOT count as 1.0!)
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            vb = mv108.evaluate_verdicts(_make_part_a(
                arm_override={'two_layer_mv102_qwen2m_oof': _arm(p50=bad, r50=bad, ff50=bad)},
                diff_mv103_override={'two_layer_mv102_qwen2m_oof_minus_two_layer_mv99_qwen2m_oof': _diff(pr_lo=bad, r1_lo=bad)},
                strat_diff_override={'two_layer_mv102_qwen2m_oof_minus_two_layer_mv99_qwen2m_oof': {'delta_pr_auc': {'ci_lo': bad}}},
                tl_vs_fun_override={'two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen': {'delta_pr_auc': {'ci_lo': bad}}},
            ))
            self.assertEqual(vb['mv108_placement_g05_verdict'], 'no_gain_over_mv103')
            self.assertEqual(vb['mv108_longctx_funnel_gain_verdict'], 'longctx_funnel_neutral_or_mixed')
            self.assertEqual(vb['mv108_two_layer_vs_funnel_only_verdict'], 'funnel_only_matches_or_beats_two_layer')

        # 5. Empty >2048 stratum safely yields neutral_or_mixed
        ve = mv108.evaluate_verdicts(_make_part_a(strat_empty=True))
        self.assertEqual(ve['mv108_longctx_funnel_gain_verdict'], 'longctx_funnel_neutral_or_mixed')


if __name__ == '__main__':
    unittest.main()
