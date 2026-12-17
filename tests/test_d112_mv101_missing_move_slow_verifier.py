"""Tests for MV-105: D-112 Two-Layer MV-101 Missing-Move Funnel -> Strong Local LLM Verifier."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import threading
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mv84_init_missing_move_detector as m101
from experiments import d112_mv101_missing_move_slow_verifier as m105
from experiments import d112_two_layer_slow_verifier as slow
from tests.test_d112_5x_g05_operational_discovery import _sha256_file, _write_json
from tests.test_d112_mv84_init_missing_move_detector import _make_synthetic_sections


SUBSTANTIVE_ROLE_NAMES = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
]


def _make_opaque_upstream_fixture(root: Path) -> dict:
    """Create 20 opaque non-JSON/non-NPZ upstream files to prove Step-1 blindness."""
    dirs = {
        'mv84': root / 'mv84-r313',
        'mv91': root / 'mv91-r313',
        'mv93': root / 'mv93-r313',
        'mv98': root / 'mv98-r313',
        'mv101': root / 'mv101-r313',
        'v3_units': root / 'v3-units',
        'v3_vectors': root / 'v3-vectors',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    groups = {
        'mv84': m105.MV84_PINNED_FILES,
        'mv91': m105.MV91_PINNED_FILES,
        'mv93': m105.MV93_PINNED_FILES,
        'mv98': m105.MV98_PINNED_FILES,
        'mv101': m105.MV101_PINNED_FILES,
        'v3_units': m105.V3_UNITS_PINNED_FILES,
        'v3_vectors': m105.V3_VECTORS_PINNED_FILES,
    }
    expected_sha256: dict[str, dict[str, str]] = {}
    for grp, names in groups.items():
        expected_sha256[grp] = {}
        for name in names:
            p = dirs[grp] / name
            p.write_bytes(b'\x00\xffOPAQUE_NOT_JSON_' + grp.encode('utf-8') + b'_' + name.encode('utf-8'))
            expected_sha256[grp][name] = _sha256_file(p)

    return {
        'mv84_dir': dirs['mv84'],
        'mv91_dir': dirs['mv91'],
        'mv93_dir': dirs['mv93'],
        'mv98_dir': dirs['mv98'],
        'mv101_dir': dirs['mv101'],
        'units_path': dirs['v3_units'] / 'units-sentence.jsonl',
        'vectors_dir': dirs['v3_vectors'],
        'out': root / 'mv105-r313',
        'record_path': root / 'mv105_prereg.json',
        'expected_sha256': expected_sha256,
    }


def _make_full_synthetic_stack(root: Path, *, seed: int = 105901) -> dict:
    """Create a complete runnable synthetic MV-84/91/93/98/101 stack with valid parity results."""
    rng = np.random.default_rng(seed)
    sections, all_docs, fold_of_doc = _make_synthetic_sections(n_docs=10, n_folds=5)
    part_b = m101._compute_part_b_base_scores(
        sections, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=5,
    )

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    orig_len_arr = part_b['orig_len']
    docs_list = part_b['docs']
    item_ids = part_b['item_ids']

    # Synthetic MV-98 and MV-101 OOF logits/probs aligned 1-to-1 with part_b
    mv98_logits = (2.0 * y_arr - 1.0) * 1.1 + rng.normal(0.0, 0.7, size=len(y_arr))
    mv98_probs = g05._sigmoid(mv98_logits)
    mv101_logits = (2.0 * y_arr - 1.0) * 1.8 + rng.normal(0.0, 0.6, size=len(y_arr))
    mv101_probs = g05._sigmoid(mv101_logits)

    hyb_base = part_b['raw_scores']['hybrid_oof']
    mv98_hyb, _ = m101._fit_oof_logistic(
        [hyb_base, mv98_probs], y_arr, folds_arr, n_folds=5, lam=1.0, arm_name='mv98_hybrid_trained_cooc_oof',
    )
    mv101_cal, _ = m101.fit_per_role_platt_oof(
        mv101_logits, y_arr, roles_arr, folds_arr, n_folds=5, n_roles=8, lam=1.0,
    )
    hyb_101, _ = m101._fit_oof_logistic(
        [hyb_base, mv101_cal], y_arr, folds_arr, n_folds=5, lam=1.0, arm_name='hybrid_mv84_large_cooc_oof',
    )
    hyb_101_3f, _ = m101._fit_oof_logistic(
        [hyb_base, mv98_probs, mv101_cal], y_arr, folds_arr,
        n_folds=5, lam=1.0, arm_name='hybrid_mv84_large_mv98_cooc_oof',
    )

    full_scores = {
        'length_base_rate': part_b['raw_scores']['length_base_rate'],
        'mv84_move_cooc': part_b['raw_scores']['mv84_move_cooc'],
        'bge_topic': part_b['raw_scores']['bge_topic'],
        'hybrid_oof': hyb_base,
        'mv98_trained_modernbert_base': mv98_probs,
        'mv98_hybrid_trained_cooc_oof': mv98_hyb,
        'mv84_init_missing_large': mv101_probs,
        'mv84_init_missing_large_cal_oof': mv101_cal,
        'hybrid_mv84_large_cooc_oof': hyb_101,
        'hybrid_mv84_large_mv98_cooc_oof': hyb_101_3f,
    }
    full_arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=5, bootstrap_draws=10, bootstrap_seed=105100,
        )
        for name, sc in full_scores.items()
    }
    ge8_mask = orig_len_arr >= 8
    ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
    ge8_arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc[ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=5, bootstrap_draws=10, bootstrap_seed=105100,
        )
        for name, sc in full_scores.items()
    }

    mv84_dir = root / 'mv84-r313'
    mv91_dir = root / 'mv91-r313'
    mv93_dir = root / 'mv93-r313'
    mv98_dir = root / 'mv98-r313'
    mv101_dir = root / 'mv101-r313'
    units_path = root / 'v3-units' / 'units-sentence.jsonl'
    vectors_dir = root / 'v3-vectors'
    for d in (mv84_dir, mv91_dir, mv93_dir, mv98_dir, mv101_dir, units_path.parent, vectors_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Write minimal mv84 files including sections_compat.jsonl with headings
    for rel in m105.MV84_PINNED_FILES:
        if rel != 'sections_compat.jsonl':
            (mv84_dir / rel).write_bytes(f'SYNTH-MV84-{rel}'.encode('utf-8'))
    with (mv84_dir / 'sections_compat.jsonl').open('w', encoding='utf-8') as fh:
        for idx, sec in enumerate(sections):
            heading = '' if idx % 3 == 0 else f'Synthetic Heading {idx}'
            obj = {
                'doc': sec['doc'],
                'section': sec['section'],
                'heading': heading,
                'paragraphs': [{'frame': p} for p in sec['paragraphs']],
            }
            fh.write(json.dumps(obj) + '\n')

    # Write mv91, mv93, mv98, mv101 freeze.json & results.json
    for d, tag in ((mv91_dir, 'mv91'), (mv93_dir, 'mv93'), (mv98_dir, 'mv98'), (mv101_dir, 'mv101')):
        _write_json(d / 'freeze.json', {'tag': tag})

    _write_json(mv91_dir / 'results.json', {
        'part_b_missing_move': {
            'raw_prob': {
                'arms': {a: full_arms[a] for a in m101.PART_B_BASE_ARMS},
            },
        },
    })
    _write_json(mv93_dir / 'results.json', {
        'part_b_missing_move_rescue': {
            'base_raw_prob': {
                'arms': {a: full_arms[a] for a in m101.PART_B_BASE_ARMS},
            },
            'policies': {
                a: {'len_gated_ge8': ge8_arms[a]} for a in m101.MV93_GE8_PARITY_ARMS
            },
        },
    })
    mv98_full_map = {
        'length_base_rate': full_arms['length_base_rate'],
        'mv84_move_cooc': full_arms['mv84_move_cooc'],
        'bge_topic': full_arms['bge_topic'],
        'hybrid_oof': full_arms['hybrid_oof'],
        'trained_modernbert_base': full_arms['mv98_trained_modernbert_base'],
        'hybrid_trained_cooc_oof': full_arms['mv98_hybrid_trained_cooc_oof'],
    }
    mv98_ge8_map = {
        'length_base_rate': ge8_arms['length_base_rate'],
        'mv84_move_cooc': ge8_arms['mv84_move_cooc'],
        'bge_topic': ge8_arms['bge_topic'],
        'hybrid_oof': ge8_arms['hybrid_oof'],
        'trained_modernbert_base': ge8_arms['mv98_trained_modernbert_base'],
        'hybrid_trained_cooc_oof': ge8_arms['mv98_hybrid_trained_cooc_oof'],
    }
    _write_json(mv98_dir / 'results.json', {
        'full_denominator': {'arms': mv98_full_map},
        'len_gated_ge8': {'arms': mv98_ge8_map},
    })
    _write_json(mv101_dir / 'results.json', {
        'full_denominator': {'arms': full_arms},
        'len_gated_ge8': {'arms': ge8_arms},
    })

    np.savez(
        mv98_dir / 'oof_predictions.npz',
        item_ids=np.asarray(item_ids),
        logits=mv98_logits,
        probs=mv98_probs,
        y=y_arr,
        folds=folds_arr,
        roles=roles_arr,
        orig_len=orig_len_arr,
        doc_ids=np.asarray(docs_list),
    )
    np.savez(
        mv101_dir / 'oof_predictions.npz',
        item_ids=np.asarray(item_ids),
        logits=mv101_logits,
        probs=mv101_probs,
        y=y_arr,
        folds=folds_arr,
        roles=roles_arr,
        orig_len=orig_len_arr,
        doc_ids=np.asarray(docs_list),
    )

    units_path.write_bytes(b'SYNTH-UNITS')
    (vectors_dir / 'vectors-sentence.npy').write_bytes(b'SYNTH-VECS-NPY')
    (vectors_dir / 'vectors-sentence.json').write_bytes(b'SYNTH-VECS-JSON')

    groups = {
        'mv84': (mv84_dir, m105.MV84_PINNED_FILES),
        'mv91': (mv91_dir, m105.MV91_PINNED_FILES),
        'mv93': (mv93_dir, m105.MV93_PINNED_FILES),
        'mv98': (mv98_dir, m105.MV98_PINNED_FILES),
        'mv101': (mv101_dir, m105.MV101_PINNED_FILES),
        'v3_units': (units_path.parent, m105.V3_UNITS_PINNED_FILES),
        'v3_vectors': (vectors_dir, m105.V3_VECTORS_PINNED_FILES),
    }
    expected_sha256: dict[str, dict[str, str]] = {}
    for grp, (base_dir, names) in groups.items():
        expected_sha256[grp] = {name: _sha256_file(base_dir / name) for name in names}

    return {
        'sections': sections,
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'mv84_dir': mv84_dir,
        'mv91_dir': mv91_dir,
        'mv93_dir': mv93_dir,
        'mv98_dir': mv98_dir,
        'mv101_dir': mv101_dir,
        'units_path': units_path,
        'vectors_dir': vectors_dir,
        'out': root / 'mv105-r313',
        'record_path': root / 'mv105_prereg.json',
        'expected_sha256': expected_sha256,
    }


def _start_mock_llm_server(responder) -> tuple[ThreadingHTTPServer, str, list[dict]]:
    """Start a local loopback OpenAI-compatible chat/completions test server."""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            received.append(body)
            status_code, payload = responder(body, len(received))
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(status_code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f'http://127.0.0.1:{port}', received


class TestMV105MissingMoveSlowVerifier(unittest.TestCase):
    def test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_opaque_upstream_fixture(Path(td))
            common = dict(
                mv84_dir=fx['mv84_dir'],
                mv91_dir=fx['mv91_dir'],
                mv93_dir=fx['mv93_dir'],
                mv98_dir=fx['mv98_dir'],
                mv101_dir=fx['mv101_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            with mock.patch('numpy.load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = m105.freeze(**common)
                ver = m105.verify_freeze(**common)

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            self.assertEqual(sorted(p.name for p in fx['out'].iterdir()), ['freeze.json'])

            # Extra file in out dir must be refused
            extra = fx['out'] / 'stray.json'
            extra.write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                m105.verify_freeze(**common)
            extra.unlink()

            # Tampered upstream file must be refused
            target = fx['mv101_dir'] / 'results.json'
            orig_bytes = target.read_bytes()
            target.write_bytes(orig_bytes + b'TAMPER')
            with self.assertRaises(SystemExit):
                m105.verify_freeze(**common)
            target.write_bytes(orig_bytes)

            # Tampered preregistration record must be refused
            rec_path = fx['record_path']
            orig_rec = rec_path.read_text(encoding='utf-8')
            rec_obj = json.loads(orig_rec)
            rec_obj['requests_sent'] = 1
            _write_json(rec_path, rec_obj)
            with self.assertRaises(SystemExit):
                m105.verify_freeze(**common)
            rec_path.write_text(orig_rec, encoding='utf-8')

            # Clean state passes again
            self.assertTrue(m105.verify_freeze(**common)['ok'])

    def test_stage1_oof_funnel_selection_3tier_cap_and_zero_fold_leakage(self) -> None:
        rng = np.random.default_rng(10501)
        n = 500
        folds = np.arange(n) % 5
        y = (rng.random(n) < 0.45).astype(np.int8)
        scores = y * 0.6 + rng.normal(0.0, 0.25, size=n)

        # Tier 1: r85 within generous cap
        mask1, taus1, r_used1, fb1 = m105.select_oof_funnel_3tier(
            scores, y, folds, n_folds=5, funnel_max_candidates=500,
        )
        self.assertEqual(r_used1, 0.85)
        self.assertFalse(fb1)
        self.assertEqual(len(taus1), 5)

        # Zero fold leakage: mutating fold 0 scores & labels must NOT change tau_0
        scores_mut = scores.copy()
        y_mut = y.copy()
        scores_mut[folds == 0] = -999.0
        y_mut[folds == 0] = 1 - y_mut[folds == 0]
        _, taus_mut, _, _ = m105.select_oof_funnel_3tier(
            scores_mut, y_mut, folds, n_folds=5, funnel_max_candidates=500,
        )
        self.assertAlmostEqual(taus1[0], taus_mut[0], places=12)

        # Tier 2: force fallback from r85 to r80
        n_r85 = sum(mask1)
        mask_r80_ref, _, _, _ = m105.select_oof_funnel_3tier(
            scores, y, folds, n_folds=5, recall_targets=(0.80,), funnel_max_candidates=500,
        )
        n_r80 = sum(mask_r80_ref)
        self.assertLess(n_r80, n_r85)
        mask2, _, r_used2, fb2 = m105.select_oof_funnel_3tier(
            scores, y, folds, n_folds=5, funnel_max_candidates=n_r80,
        )
        self.assertEqual(r_used2, 0.80)
        self.assertTrue(fb2)
        self.assertEqual(sum(mask2), n_r80)

        # Tier 3: force fallback all the way to r75
        mask3, _, r_used3, fb3 = m105.select_oof_funnel_3tier(
            scores, y, folds, n_folds=5, funnel_max_candidates=1,
        )
        self.assertEqual(r_used3, 0.75)
        self.assertTrue(fb3)
        self.assertLessEqual(sum(mask3), n_r80)

    def test_blinded_section_view_and_prompt_zero_leakage(self) -> None:
        self.assertEqual(list(m105.SUBSTANTIVE_ROLE_DEFINITIONS.keys()), SUBSTANTIVE_ROLE_NAMES)
        paragraphs = [
            ['Role zero sentence A.', 'Role two sentence B.', 'UNANNOTATED_CONTEXT_SENTENCE.'],
            ['Role zero sentence C.', 'Other transition sentence.'],
        ]
        sent_roles = {(0, 0): 0, (0, 1): 2, (1, 0): 0, (1, 1): 8}

        # Positive deletion of role 0 removes ALL role 0 sentences and unannotated context
        pos_text = m105.render_section_prose(paragraphs, sent_roles, delete_role=0)
        self.assertNotIn('Role zero sentence A', pos_text)
        self.assertNotIn('Role zero sentence C', pos_text)
        self.assertNotIn('UNANNOTATED_CONTEXT_SENTENCE', pos_text)
        self.assertIn('Role two sentence B', pos_text)
        self.assertIn('Other transition sentence', pos_text)

        # Negative intact view retains role 0, role 2, and other, still skips unannotated context
        neg_text = m105.render_section_prose(paragraphs, sent_roles, delete_role=None)
        self.assertIn('Role zero sentence A', neg_text)
        self.assertIn('Role zero sentence C', neg_text)
        self.assertNotIn('UNANNOTATED_CONTEXT_SENTENCE', neg_text)

        item = {
            'item_id': 'B_secret_doc_42__secret_sec_9__r0__pos',
            'doc': 'secret_doc_42',
            'section': 'secret_sec_9',
            'y': 1,
            'fast_score': 0.9876,
            'heading': '',
            'section_text': pos_text,
            'role_name': 'propose_or_recommend',
            'role_definition': m105.SUBSTANTIVE_ROLE_DEFINITIONS['propose_or_recommend'],
        }
        prompt = m105.format_missing_move_prompt(item)
        self.assertIn('(no heading)', prompt)
        self.assertIn('<<<SECTION_TEXT>>>', prompt)
        self.assertIn('<<<CANDIDATE_MISSING_MOVE>>>', prompt)
        self.assertIn('propose_or_recommend', prompt)
        self.assertIn(m105.SUBSTANTIVE_ROLE_DEFINITIONS['propose_or_recommend'], prompt)
        for forbidden in ('secret_doc_42', 'secret_sec_9', '0.9876', 'deleted', '__pos'):
            self.assertNotIn(forbidden, prompt)

    def test_json_schema_validator_think_stripping_and_truncation(self) -> None:
        valid = {
            'role_expected_in_section': True,
            'role_already_present': False,
            'missing_severity': 8,
            'missing_flag': True,
            'reason_code': 'clear_gap_expected',
        }
        self.assertEqual(m105.validate_missing_move_response(valid), valid)

        # bool for missing_severity must fail
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'missing_severity': True}))
        # out of range / float must fail
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'missing_severity': -1}))
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'missing_severity': 11}))
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'missing_severity': 5.0}))
        # int for boolean fields must fail
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'role_expected_in_section': 1}))
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'role_already_present': 0}))
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'missing_flag': 1}))
        # invalid reason_code must fail
        self.assertIsNone(m105.validate_missing_move_response({**valid, 'reason_code': 'invented_code'}))
        # missing key must fail
        missing_key = dict(valid)
        missing_key.pop('reason_code')
        self.assertIsNone(m105.validate_missing_move_response(missing_key))

        # <think> stripping works cleanly
        raw_text = '<think>Considering section...</think>\n' + json.dumps(valid)
        obj, _ = slow._extract_json_object(raw_text)
        self.assertEqual(m105.validate_missing_move_response(obj), valid)

        # Truncation guard in verify(): finish_reason='length' with truncated JSON records truncated_max_tokens
        with tempfile.TemporaryDirectory() as td:
            fx = _make_opaque_upstream_fixture(Path(td))
            common = dict(
                mv84_dir=fx['mv84_dir'],
                mv91_dir=fx['mv91_dir'],
                mv93_dir=fx['mv93_dir'],
                mv98_dir=fx['mv98_dir'],
                mv101_dir=fx['mv101_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            m105.freeze(**common)
            ver = m105.verify_freeze(**common)
            _write_json(fx['out'] / 'funnel_manifest.json', {
                'row': m105.ROW,
                'gate': m105.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'query_order': ['trunc_item'],
                'funnel_items': [{
                    'item_id': 'trunc_item',
                    'heading': 'Results',
                    'section_text': 'Measured value was 4.2.',
                    'role_name': 'state_limitation_or_caveat',
                    'role_definition': m105.SUBSTANTIVE_ROLE_DEFINITIONS['state_limitation_or_caveat'],
                }],
            })

            def trunc_responder(body, call_idx):
                if call_idx <= 2:
                    return 200, {'choices': [{'message': {'content': json.dumps(valid)}, 'finish_reason': 'stop'}]}
                return 200, {'choices': [{'message': {'content': '<think>unfinished...'}, 'finish_reason': 'length'}]}

            server, url, _ = _start_mock_llm_server(trunc_responder)
            try:
                summary = m105.verify(
                    'qwen4_35b', **common,
                    base_url=url, model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True, backoff_base=0.0,
                )
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(summary['items_failed'], 1)
            self.assertEqual(summary['truncated_max_tokens'], m105.MAX_ATTEMPTS)
            jrow = json.loads((fx['out'] / 'missing_qwen4_35b.jsonl').read_text(encoding='utf-8').strip())
            self.assertEqual(jrow['error'], 'truncated_max_tokens')

    def test_verify_loopback_guards_smoke_resume_and_d089_unload(self) -> None:
        # Check D-089 unload command for both arms (including literal dot escaping)
        cmd_q4 = m105.build_d089_unload_command('qwen4_35b')
        cmd_q38 = m105.build_d089_unload_command('qwen38_27b')
        self.assertIn('verify_summary_qwen4_35b.json', cmd_q4)
        self.assertIn('qwen4-35b-a3b-iq4', cmd_q4)
        self.assertIn('verify_summary_qwen38_27b.json', cmd_q38)
        self.assertIn(r'qwen3\.8-27b-hq', cmd_q38)

        with tempfile.TemporaryDirectory() as td:
            fx = _make_opaque_upstream_fixture(Path(td))
            common = dict(
                mv84_dir=fx['mv84_dir'],
                mv91_dir=fx['mv91_dir'],
                mv93_dir=fx['mv93_dir'],
                mv98_dir=fx['mv98_dir'],
                mv101_dir=fx['mv101_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            m105.freeze(**common)
            ver = m105.verify_freeze(**common)

            # Minimal synthetic funnel_manifest.json with 2 items
            manifest = {
                'row': m105.ROW,
                'gate': m105.GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'query_order': ['item_b', 'item_a'],
                'funnel_items': [
                    {
                        'item_id': 'item_a',
                        'heading': 'Methods',
                        'section_text': 'We collected 10 samples.',
                        'role_name': 'state_limitation_or_caveat',
                        'role_definition': m105.SUBSTANTIVE_ROLE_DEFINITIONS['state_limitation_or_caveat'],
                    },
                    {
                        'item_id': 'item_b',
                        'heading': '(no heading)',
                        'section_text': 'Results showed a 5% rise.',
                        'role_name': 'explain_mechanism_or_cause',
                        'role_definition': m105.SUBSTANTIVE_ROLE_DEFINITIONS['explain_mechanism_or_cause'],
                    },
                ],
            }
            _write_json(fx['out'] / 'funnel_manifest.json', manifest)

            # Unknown arm refused
            with self.assertRaises(SystemExit):
                m105.verify('unknown_arm', **common)

            # Non-loopback without GQ_LEASE / GQ_MODEL or mismatched GQ_MODEL refused
            with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'L1', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'}, clear=False):
                with self.assertRaises(SystemExit):
                    m105.verify('qwen4_35b', **common, base_url='http://127.0.0.1:9', allow_loopback_test=False)

            def responder(body, call_idx):
                user_msg = body['messages'][-1]['content']
                is_smoke = 'synthetic smoke' in user_msg.lower() or 'widget' in user_msg.lower()
                ans = {
                    'role_expected_in_section': True,
                    'role_already_present': False,
                    'missing_severity': 7 if not is_smoke else 8,
                    'missing_flag': True,
                    'reason_code': 'clear_gap_expected',
                }
                return 200, {
                    'choices': [{'message': {'content': '<think>ok</think>' + json.dumps(ans)}, 'finish_reason': 'stop'}],
                }

            server, url, received = _start_mock_llm_server(responder)
            try:
                summary1 = m105.verify(
                    'qwen4_35b', **common,
                    base_url=url, model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True, backoff_base=0.0,
                )
                self.assertTrue(summary1['smoke_ok'])
                self.assertEqual(summary1['items_ok'], 2)
                self.assertEqual(summary1['items_failed'], 0)
                # 2 synthetic smoke items + 2 real items = 4 requests; smoke ran first
                self.assertEqual(len(received), 4)
                self.assertIn('Results showed a 5% rise.', received[2]['messages'][-1]['content'])
                self.assertIn('We collected 10 samples.', received[3]['messages'][-1]['content'])

                # Resume run: 0 new requests sent
                summary2 = m105.verify(
                    'qwen4_35b', **common,
                    base_url=url, model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True, backoff_base=0.0,
                )
                self.assertEqual(summary2['requests_sent'], 0)
                self.assertEqual(summary2['items_skipped_resume'], 2)
                self.assertEqual(len(received), 4)
            finally:
                server.shutdown()
                server.server_close()

    def test_end_to_end_synthetic_build_funnel_verify_and_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_full_synthetic_stack(Path(td))
            common = dict(
                mv84_dir=fx['mv84_dir'],
                mv91_dir=fx['mv91_dir'],
                mv93_dir=fx['mv93_dir'],
                mv98_dir=fx['mv98_dir'],
                mv101_dir=fx['mv101_dir'],
                units_path=fx['units_path'],
                vectors_dir=fx['vectors_dir'],
                out=fx['out'],
                record_path=fx['record_path'],
                expected_sha256=fx['expected_sha256'],
            )
            m105.freeze(**common)

            load_ret = (fx['sections'], SUBSTANTIVE_ROLE_NAMES, fx['all_docs'], fx['fold_of_doc'])
            with mock.patch.object(m105, '_load_mv84_sections_for_part_b', return_value=load_ret):
                manifest = m105.build_funnel(**common, check_parity=True)

            self.assertTrue(manifest['build_parity_check']['ok'])
            self.assertGreater(manifest['n_funnel_candidates'], 0)
            self.assertEqual(len(manifest['query_order']), manifest['n_funnel_candidates'])
            self.assertEqual(manifest['selected_recall_target'], 0.85)

            # Run loopback verify for both arms
            def responder(body, call_idx):
                user_msg = body['messages'][-1]['content']
                sev = 8 if 'ROLE_TOKEN_0' not in user_msg else 2
                ans = {
                    'role_expected_in_section': sev >= 5,
                    'role_already_present': sev < 5,
                    'missing_severity': sev,
                    'missing_flag': sev >= 5,
                    'reason_code': 'clear_gap_expected' if sev >= 5 else 'already_covered',
                }
                return 200, {
                    'choices': [{'message': {'content': json.dumps(ans)}, 'finish_reason': 'stop'}],
                }

            server, url, _ = _start_mock_llm_server(responder)
            try:
                for arm in m105.MODEL_ARMS:
                    s = m105.verify(
                        arm, **common,
                        base_url=url, model=str(m105.MODEL_ARM_SPECS[arm]['default_alias']),
                        allow_loopback_test=True, backoff_base=0.0,
                    )
                    self.assertEqual(s['items_failed'], 0)
            finally:
                server.shutdown()
                server.server_close()

            with mock.patch.object(m105, '_load_mv84_sections_for_part_b', return_value=load_ret):
                res = m105.evaluate(**common, bootstrap_draws=20, check_parity=True)

            self.assertTrue(res['parity_check']['ok'])
            self.assertEqual(set(res['full_denominator']['arms'].keys()), set(m105.ALL_EVAL_ARMS))
            self.assertEqual(set(res['len_gated_ge8']['arms'].keys()), set(m105.ALL_EVAL_ARMS))
            self.assertEqual(set(res['per_role_breakdown']['two_layer_mv101_qwen2m_oof'].keys()), set(SUBSTANTIVE_ROLE_NAMES))
            self.assertIn('mv105_missing_g05_verdict', res['verdicts'])
            self.assertIn('mv105_missing_len_gated_verdict', res['verdicts'])
            self.assertIn('mv105_two_layer_vs_funnel_only_verdict', res['verdicts'])
            self.assertIn('qwen4_35b', res['verifier_telemetry'])
            self.assertIn('qwen38_27b', res['verifier_telemetry'])

            # OOF standardization strictly inside training folds: mutating held-out fold 0 features
            # must NOT change fold 0's training mu/sigma/weights/intercept
            all_meta = manifest['all_items_meta']
            folds_vec = np.asarray([int(m['fold']) for m in all_meta], dtype=np.int64)
            y_vec = np.asarray([int(m['y']) for m in all_meta], dtype=np.int8)
            f0 = np.asarray([float(m['hybrid_mv84_large_cooc_oof']) for m in all_meta], dtype=np.float64)
            f1 = np.asarray([float(m['mv84_init_missing_large_cal_oof']) for m in all_meta], dtype=np.float64)
            f2 = np.asarray([1.0 if m['in_funnel'] else 0.0 for m in all_meta], dtype=np.float64)
            f3 = np.where(f2 > 0.5, 0.7, 0.0)
            _, info_a = m105.mv100._fit_multi_feature_oof_logistic([f0, f1, f2, f3], y_vec, folds_vec, n_folds=5, lam=1.0)
            f0_mut = f0.copy()
            f0_mut[folds_vec == 0] = 12345.0
            _, info_b = m105.mv100._fit_multi_feature_oof_logistic([f0_mut, f1, f2, f3], y_vec, folds_vec, n_folds=5, lam=1.0)
            self.assertEqual(info_a['0']['mu'], info_b['0']['mu'])
            self.assertEqual(info_a['0']['sigma'], info_b['0']['sigma'])
            self.assertEqual(info_a['0']['weights'], info_b['0']['weights'])
            self.assertEqual(info_a['0']['intercept'], info_b['0']['intercept'])

            # Parity mismatch refusal test: perturb mv101/results.json and re-evaluate with expected_sha256=None
            bad_mv101 = json.loads((fx['mv101_dir'] / 'results.json').read_text(encoding='utf-8'))
            bad_mv101['full_denominator']['arms']['hybrid_mv84_large_cooc_oof']['pr_auc']['figure'] = 0.01
            _write_json(fx['mv101_dir'] / 'results.json', bad_mv101)
            # Re-freeze hashes are bypassed by calling _verify_parity directly
            with self.assertRaises(SystemExit):
                m105._verify_parity(
                    res['full_denominator']['arms'],
                    res['len_gated_ge8']['arms'],
                    fx['mv91_dir'] / 'results.json',
                    fx['mv93_dir'] / 'results.json',
                    fx['mv98_dir'] / 'results.json',
                    fx['mv101_dir'] / 'results.json',
                )

    def test_evaluate_verdicts_all_branches_and_none_nan_bool_safety(self) -> None:
        def _arm(p50=0.50, r50=0.40, ff50=2.0):
            return {
                'precision_at_r50': {'figure': p50},
                'recall_at_r50': {'figure': r50},
                'unperturbed_ff_per_doc_at_r50': {'figure': ff50},
            }

        def _diff(pr_lo=-0.05, r1_lo=-0.05):
            return {
                'delta_pr_auc': {'ci_lo': pr_lo},
                'delta_recall_at_1ff': {'ci_lo': r1_lo},
            }

        def _make_slice(arm_override=None, diff_override=None):
            arms = {a: _arm() for a in m105.MV105_ARMS}
            if arm_override:
                arms.update(arm_override)
            diffs = {}
            for a in m105.MV105_ARMS:
                diffs[f'{a}_minus_hybrid_mv84_large_cooc_oof'] = _diff()
            diffs['two_layer_mv101_qwen2m_oof_minus_mv105_funnel_2m_qwen'] = _diff()
            if diff_override:
                diffs.update(diff_override)
            return {'arms': arms, 'paired_diffs': diffs}

        # 1. All null / no gain
        v0 = m105.evaluate_verdicts(_make_slice(), _make_slice())
        self.assertEqual(v0['mv105_missing_g05_verdict'], 'no_gain_over_mv101_hybrid')
        self.assertEqual(v0['mv105_missing_len_gated_verdict'], 'no_gain_on_len_gated')
        self.assertEqual(v0['mv105_two_layer_vs_funnel_only_verdict'], 'slow_verifier_no_gain')

        # 2. None / NaN / inf / bool safety: True must NEVER pass >= 0.70 or > 0.0; False must NEVER pass <= 1.0
        bad_full = _make_slice(
            arm_override={'two_layer_mv101_qwen2m_oof': _arm(p50=True, r50=True, ff50=False)},
            diff_override={
                'two_layer_mv101_qwen2m_oof_minus_hybrid_mv84_large_cooc_oof': _diff(pr_lo=True, r1_lo=math.nan),
                'two_layer_mv101_qwen2m_oof_minus_mv105_funnel_2m_qwen': _diff(pr_lo=math.inf, r1_lo=None),
            },
        )
        v_bad = m105.evaluate_verdicts(bad_full, bad_full)
        self.assertEqual(v_bad['mv105_missing_g05_verdict'], 'no_gain_over_mv101_hybrid')
        self.assertEqual(v_bad['mv105_missing_len_gated_verdict'], 'no_gain_on_len_gated')
        self.assertEqual(v_bad['mv105_two_layer_vs_funnel_only_verdict'], 'slow_verifier_no_gain')

        # 3. Middle branches on all 3 axes
        mid_full = _make_slice(
            diff_override={'mv105_funnel_2m_qwen_minus_hybrid_mv84_large_cooc_oof': _diff(pr_lo=0.01, r1_lo=-0.01)},
        )
        mid_ge8 = _make_slice(
            diff_override={'mv105_funnel_qwen4_minus_hybrid_mv84_large_cooc_oof': _diff(pr_lo=-0.01, r1_lo=0.02)},
        )
        v_mid = m105.evaluate_verdicts(mid_full, mid_ge8)
        self.assertEqual(v_mid['mv105_missing_g05_verdict'], 'beats_mv101_hybrid_below_g05_bar')
        self.assertEqual(v_mid['mv105_missing_len_gated_verdict'], 'beats_mv101_on_len_gated_below_bar')
        self.assertEqual(v_mid['mv105_two_layer_vs_funnel_only_verdict'], 'slow_verifier_helps_in_either_form')

        # 4. Top branches on all 3 axes
        top_full = _make_slice(
            arm_override={'two_layer_mv101_qwen2m_oof': _arm(p50=0.72, r50=0.55, ff50=0.90)},
            diff_override={
                'two_layer_mv101_qwen2m_oof_minus_hybrid_mv84_large_cooc_oof': _diff(pr_lo=0.02, r1_lo=0.01),
                'two_layer_mv101_qwen2m_oof_minus_mv105_funnel_2m_qwen': _diff(pr_lo=0.01, r1_lo=-0.01),
            },
        )
        top_ge8 = _make_slice(
            arm_override={'mv105_funnel_qwen38': _arm(p50=0.70, r50=0.50, ff50=1.00)},
        )
        v_top = m105.evaluate_verdicts(top_full, top_ge8)
        self.assertEqual(v_top['mv105_missing_g05_verdict'], 'rescues_missing_move_to_g05_bar')
        self.assertEqual(v_top['mv105_missing_len_gated_verdict'], 'clears_g05_bar_on_len_gated')
        self.assertEqual(v_top['mv105_two_layer_vs_funnel_only_verdict'], 'two_layer_beats_funnel_only_and_fast')


if __name__ == '__main__':
    unittest.main()
