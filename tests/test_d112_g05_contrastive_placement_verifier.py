"""Tests for MV-111 Step 1: D-112 G-05 Placement Contrastive Stage-2 Verifier Rescue (Blind Freeze)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import d112_g05_contrastive_placement_verifier as mv111
from experiments import d112_mv102_zero_trunc_funnel_placement as mv108
from tests.test_d112_5x_g05_operational_discovery import _sha256_file
from tests.test_d112_mv102_zero_trunc_funnel_placement import (
    _build_synthetic_mv108_fixture,
    _common_kwargs as _mv108_common_kwargs,
)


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


def _build_synthetic_mv111_fixture(
    root: Path,
    *,
    opaque_bytes_for_blindness: bool = False,
    n_docs: int = 10,
    sections_per_doc: int = 3,
    paras_per_sec: int = 3,
    seed: int = 111901,
) -> dict:
    """Build synthetic upstream fixture (9 pinned files: mv108 5 + mv103 4) for MV-111 tests."""
    mv111_out = root / 'mv111-r313'
    record_path = root / 'mv111_prereg.json'

    if opaque_bytes_for_blindness:
        mv108_dir = root / 'mv108-r313'
        mv103_dir = root / 'mv103-r313'
        mv108_dir.mkdir(parents=True, exist_ok=True)
        mv103_dir.mkdir(parents=True, exist_ok=True)
        expected_sha256: dict[str, dict[str, str]] = {'mv108': {}, 'mv103': {}}
        for grp, d, names in (
            ('mv108', mv108_dir, mv111.MV108_PINNED_FILES),
            ('mv103', mv103_dir, mv111.MV103_PINNED_FILES),
        ):
            for name in names:
                p = d / name
                p.write_bytes(b'\x00\xffNOT_JSON_OPAQUE_' + grp.encode('utf-8') + b'_' + name.encode('utf-8'))
                expected_sha256[grp][name] = _sha256_file(p)
        return {
            'mv108_dir': mv108_dir,
            'mv103_dir': mv103_dir,
            'mv111_out': mv111_out,
            'record_path': record_path,
            'expected_sha256': expected_sha256,
        }

    fx108 = _build_synthetic_mv108_fixture(
        root,
        opaque_bytes_for_blindness=False,
        n_docs=n_docs,
        sections_per_doc=sections_per_doc,
        paras_per_sec=paras_per_sec,
        seed=seed,
    )
    kw108 = _mv108_common_kwargs(fx108)
    mv108.freeze(**kw108)
    manifest108 = mv108.build_funnel(**kw108, check_parity=True)

    def _mv108_handler(_idx: int, _body: dict):
        text = json.dumps({'misplaced': True, 'score': 4, 'better_paragraph': 1})
        return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}

    server, url, _ = _start_fake_llm_server(_mv108_handler)
    try:
        for arm in mv108.MODEL_ARMS:
            mv108.verify(arm, **kw108, base_url=url, allow_loopback_test=True, backoff_base=0.0)
    finally:
        server.shutdown()
        server.server_close()

    mv108_res = mv108.evaluate(**kw108, bootstrap_draws=10, check_parity=True)
    mv108_dir = fx108['mv108_out']
    mv103_dir = fx108['mv103_dir']
    expected_sha256 = {
        'mv108': {name: _sha256_file(mv108_dir / name) for name in mv111.MV108_PINNED_FILES},
        'mv103': {name: _sha256_file(mv103_dir / name) for name in mv111.MV103_PINNED_FILES},
    }
    return {
        'mv108_dir': mv108_dir,
        'mv103_dir': mv103_dir,
        'mv111_out': mv111_out,
        'record_path': record_path,
        'expected_sha256': expected_sha256,
        'manifest108': manifest108,
        'mv108_results': mv108_res,
    }


def _common_kwargs(fx: dict) -> dict:
    return dict(
        mv108_dir=fx['mv108_dir'],
        mv103_dir=fx['mv103_dir'],
        out=fx['mv111_out'],
        record_path=fx['record_path'],
        expected_sha256=fx['expected_sha256'],
    )


class TestMV111ContrastivePlacementVerifier(unittest.TestCase):
    def test_step1_blindness_hashes_9_opaque_bytes_only_and_verify_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv111_fixture(Path(td), opaque_bytes_for_blindness=True)
            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv111.freeze(**_common_kwargs(fx))
                ver = mv111.verify_freeze(**_common_kwargs(fx))

            self.assertTrue(ver['ok'])
            self.assertEqual(ver['files'], ['freeze.json'])
            self.assertEqual(sorted(p.name for p in fx['mv111_out'].iterdir()), ['freeze.json'])
            self.assertIs(frz['step2_run'], False)
            self.assertIs(frz['upstream_json_parsed'], False)
            self.assertIs(frz['np_load_called'], False)
            self.assertEqual(frz['gpu_fits_run'], 0)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertEqual(frz['cloud_spend_usd'], 0.0)
            total_hashed = sum(len(v) for v in frz['upstream_sha256'].values())
            self.assertEqual(total_hashed, 9)

            # Extra Step-2 file rejected unless allow_step2_outputs=True
            (fx['mv111_out'] / 'contrastive_qwen4_35b.jsonl').write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=False)
            ver2 = mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)
            self.assertTrue(ver2['ok'])
            (fx['mv111_out'] / 'contrastive_qwen4_35b.jsonl').unlink()

            # Tampering any upstream byte fails closed
            (fx['mv108_dir'] / 'funnel_manifest.json').write_bytes(b'TAMPERED_MV108')
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx))

    def test_contrastive_prompt_blindness_validator_and_score_formula(self) -> None:
        item = {
            'item_id': 'A_sec0001_pos_p0_i1_to_p1',
            'doc': 'SECRET_DOC_ID_999',
            'section': 'SECRET_SECTION_XYZ',
            'y': 1,
            'bge_centred_loo': 0.987654,
            'hybrid_mv102_mv97_bge_oof': 0.876543,
            'n_paragraphs': 3,
            'target_para_idx': 1,
            'target_sent_idx': 0,
            'true_home_paragraph': 1,
            'paragraphs': [
                ['Alpha methods sentence one.', 'Alpha methods sentence two.'],
                ['Beta misplaced target sentence.', 'Beta results sentence two.'],
                ['Gamma discussion sentence one.', 'Gamma discussion sentence two.'],
            ],
        }
        prompt = mv111.format_contrastive_prompt(item)
        self.assertIn('P0:', prompt)
        self.assertIn('P1:', prompt)
        self.assertIn('P2:', prompt)
        self.assertIn('<<<TARGET>>> Beta misplaced target sentence. <<</TARGET>>>', prompt)
        for forbidden in ('SECRET_DOC_ID_999', 'SECRET_SECTION_XYZ', '0.987654', '0.876543', 'A_sec0001_pos'):
            self.assertNotIn(forbidden, prompt)

        valid_alt = {
            'current_para_fit': 2,
            'best_alt_para_idx': 0,
            'best_alt_para_fit': 8,
            'removal_improves_current_para': 6,
            'misplaced_flag': True,
            'reason_code': mv111.CONTRASTIVE_REASON_CODES[1],
        }
        v_alt = mv111.validate_contrastive_response(valid_alt, n_paragraphs=3, target_para_idx=1)
        self.assertEqual(v_alt, valid_alt)
        self.assertAlmostEqual(mv111.compute_contrastive_score(v_alt), 0.7, places=12)

        valid_none = {
            'current_para_fit': 10,
            'best_alt_para_idx': -1,
            'best_alt_para_fit': 0,
            'removal_improves_current_para': 0,
            'misplaced_flag': False,
            'reason_code': mv111.CONTRASTIVE_REASON_CODES[0],
        }
        v_none = mv111.validate_contrastive_response(valid_none, n_paragraphs=3, target_para_idx=1)
        self.assertEqual(v_none, valid_none)
        self.assertAlmostEqual(mv111.compute_contrastive_score(v_none), 0.0, places=12)

        max_case = {
            'current_para_fit': 0,
            'best_alt_para_idx': 2,
            'best_alt_para_fit': 10,
            'removal_improves_current_para': 10,
            'misplaced_flag': True,
            'reason_code': mv111.CONTRASTIVE_REASON_CODES[1],
        }
        self.assertAlmostEqual(mv111.compute_contrastive_score(max_case), 1.0, places=12)

        # Reject bool for int, out-of-range scores, invalid best_alt_para_idx, bad flag/reason
        bad_cases = [
            {**valid_alt, 'current_para_fit': True},
            {**valid_alt, 'best_alt_para_idx': False},
            {**valid_alt, 'best_alt_para_fit': True},
            {**valid_alt, 'removal_improves_current_para': False},
            {**valid_alt, 'current_para_fit': -1},
            {**valid_alt, 'current_para_fit': 11},
            {**valid_alt, 'best_alt_para_fit': -1},
            {**valid_alt, 'best_alt_para_fit': 11},
            {**valid_alt, 'removal_improves_current_para': -1},
            {**valid_alt, 'removal_improves_current_para': 11},
            {**valid_alt, 'best_alt_para_idx': 1},   # equals target_para_idx!
            {**valid_alt, 'best_alt_para_idx': 3},   # >= n_paragraphs
            {**valid_alt, 'best_alt_para_idx': -2},  # < -1
            {**valid_alt, 'misplaced_flag': 1},      # int not bool
            {**valid_alt, 'reason_code': 'not_a_valid_reason'},
        ]
        for bad in bad_cases:
            self.assertIsNone(
                mv111.validate_contrastive_response(bad, n_paragraphs=3, target_para_idx=1),
                f'should reject {bad}',
            )
        self.assertIsNone(mv111.validate_contrastive_response('not_a_dict', n_paragraphs=3, target_para_idx=1))  # type: ignore[arg-type]

    def test_verify_loopback_gq_guard_smoke_resume_and_d089_unload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv111_fixture(Path(td))
            mv111.freeze(**_common_kwargs(fx))
            manifest108 = fx['manifest108']
            n_funnel = manifest108['part_a']['n_funnel_candidates']

            def _handler(req_idx: int, body: dict):
                user_msg = body['messages'][1]['content']
                # Pick a valid alternative paragraph index != current target paragraph
                cur_p = 0
                for line in user_msg.splitlines():
                    if '<<<TARGET>>>' in line and line.startswith('P'):
                        cur_p = int(line.split(':', 1)[0][1:])
                        break
                alt_p = 1 if cur_p == 0 else 0
                payload = {
                    'current_para_fit': 2,
                    'best_alt_para_idx': alt_p,
                    'best_alt_para_fit': 8,
                    'removal_improves_current_para': 7,
                    'misplaced_flag': True,
                    'reason_code': mv111.CONTRASTIVE_REASON_CODES[1],
                }
                text = json.dumps(payload)
                if req_idx == 1:
                    text = '<think>contrastive reasoning</think>\n' + text
                return 200, {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}

            server, url, state = _start_fake_llm_server(_handler)
            try:
                # Strict runtime guard rejects missing GQ_LEASE_ID / mismatched GQ_MODEL when allow_loopback_test=False
                with mock.patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(SystemExit):
                        mv111.verify('qwen4_35b', **_common_kwargs(fx), base_url=url, allow_loopback_test=False)
                with mock.patch.dict(
                    os.environ,
                    {'GQ_LEASE_ID': 'lease123', 'GQ_MODEL': 'c0.qwen3.8-27b-hq'},
                    clear=True,
                ):
                    with self.assertRaises(SystemExit):
                        mv111.verify('qwen4_35b', **_common_kwargs(fx), base_url=url, allow_loopback_test=False)

                # Valid loopback verify for qwen4_35b
                s1 = mv111.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertTrue(s1['smoke_ok'])
                self.assertEqual(s1['total_funnel_items'], n_funnel)
                self.assertEqual(s1['items_ok'], n_funnel)
                self.assertEqual(s1['items_failed'], 0)
                self.assertEqual(s1['requests_sent'], 2 + n_funnel)
                self.assertEqual(state['requests'][0]['body']['max_tokens'], 16384)
                self.assertEqual(state['requests'][0]['body']['temperature'], 0.0)
                self.assertTrue((fx['mv111_out'] / 'contrastive_qwen4_35b.jsonl').is_file())
                self.assertTrue((fx['mv111_out'] / 'verify_summary_qwen4_35b.json').is_file())

                # Resume run sends ZERO additional requests
                req_before = len(state['requests'])
                s2 = mv111.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(len(state['requests']), req_before)
                self.assertEqual(s2['requests_sent'], 0)
                self.assertEqual(s2['items_skipped_resume'], n_funnel)

                # Verify qwen38_27b as well
                s38 = mv111.verify(
                    'qwen38_27b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c2.qwen3.8-27b-hq',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
                self.assertEqual(s38['max_tokens'], 8192)
                self.assertEqual(s38['items_ok'], n_funnel)
                self.assertEqual(s38['items_failed'], 0)
            finally:
                server.shutdown()
                server.server_close()

            # D-089 unload commands pass bash -n and properly escape dots in qwen3.8-27b-hq
            for arm in mv111.MODEL_ARMS:
                cmd = mv111.build_d089_unload_command(arm, out=fx['mv111_out'])
                self.assertIn('MV-111', cmd)
                self.assertIn('/api/models/unload/', cmd)
                proc = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
            cmd38 = mv111.build_d089_unload_command('qwen38_27b', out=fx['mv111_out'])
            self.assertIn(r'qwen3\.8-27b-hq', cmd38)

    def test_synthetic_evaluate_parity_7_arms_hits_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv111_fixture(Path(td))
            mv111.freeze(**_common_kwargs(fx))
            manifest108 = fx['manifest108']
            funnel_items = manifest108['part_a']['funnel_items']
            # Map target sentence text -> item for deterministic synthetic responses
            by_target_text = {}
            for it in funnel_items:
                t_text = it['paragraphs'][int(it['target_para_idx'])][int(it['target_sent_idx'])]
                by_target_text[t_text] = it

            def _handler(_idx: int, body: dict):
                user_msg = body['messages'][1]['content']
                matched = None
                for t_text, it in by_target_text.items():
                    if f'<<<TARGET>>> {t_text} <<</TARGET>>>' in user_msg:
                        matched = it
                        break
                if matched is None:
                    # Synthetic smoke item
                    cur_p = 0
                    for line in user_msg.splitlines():
                        if '<<<TARGET>>>' in line and line.startswith('P'):
                            cur_p = int(line.split(':', 1)[0][1:])
                            break
                    payload = {
                        'current_para_fit': 3,
                        'best_alt_para_idx': 1 if cur_p == 0 else 0,
                        'best_alt_para_fit': 8,
                        'removal_improves_current_para': 7,
                        'misplaced_flag': True,
                        'reason_code': mv111.CONTRASTIVE_REASON_CODES[1],
                    }
                elif matched['y'] == 1:
                    home_0 = int(matched['true_home_paragraph']) - 1
                    payload = {
                        'current_para_fit': 1,
                        'best_alt_para_idx': home_0,
                        'best_alt_para_fit': 9,
                        'removal_improves_current_para': 9,
                        'misplaced_flag': True,
                        'reason_code': mv111.CONTRASTIVE_REASON_CODES[1],
                    }
                else:
                    payload = {
                        'current_para_fit': 9,
                        'best_alt_para_idx': -1,
                        'best_alt_para_fit': 2,
                        'removal_improves_current_para': 1,
                        'misplaced_flag': False,
                        'reason_code': mv111.CONTRASTIVE_REASON_CODES[0],
                    }
                return 200, {'choices': [{'message': {'content': json.dumps(payload)}, 'finish_reason': 'stop'}]}

            server, url, _ = _start_fake_llm_server(_handler)
            try:
                for arm in mv111.MODEL_ARMS:
                    mv111.verify(arm, **_common_kwargs(fx), base_url=url, allow_loopback_test=True, backoff_base=0.0)
            finally:
                server.shutdown()
                server.server_close()

            res = mv111.evaluate(**_common_kwargs(fx), bootstrap_draws=10, check_parity=True)
            self.assertTrue(res['parity_check']['ok'])
            self.assertGreater(res['parity_check']['checked_fields'], 0)
            self.assertLessEqual(res['parity_check']['max_abs_diff'], mv111.PARITY_ATOL)

            pa = res['part_a_placement']
            for base_arm in mv111.BASELINE_ARMS:
                self.assertIn(base_arm, pa['arms'])
            self.assertEqual(len(mv111.PRIMARY_PLACEMENT_ARMS), 7)
            for arm in mv111.PRIMARY_PLACEMENT_ARMS:
                self.assertIn(arm, pa['arms'])
                self.assertIn(f'{arm}_minus_two_layer_mv102_qwen2m_oof', pa['paired_diffs_vs_mv108_two_layer'])
                self.assertIn(f'{arm}_minus_two_layer_mv99_qwen2m_oof', pa['paired_diffs_vs_mv103_two_layer'])
                self.assertIn(f'{arm}_minus_mv108_mv102_funnel_2m_qwen', pa['paired_diffs_vs_mv108_funnel'])

            # All positives predicted exact 0-based true_home_paragraph - 1 => 100% hit rate
            hits = pa['target_paragraph_hit_rate']
            for arm in ('contrastive_qwen4_35b', 'contrastive_qwen38_27b'):
                self.assertIn(arm, hits)
                self.assertEqual(hits[arm]['detected_positives']['rate'], 1.0)
                self.assertEqual(hits[arm]['all_funnel_positives']['rate'], 1.0)

            v = res['verdicts']
            self.assertIn(
                v['mv111_placement_g05_rescue_verdict'],
                ('rescues_placement_to_g05_bar', 'beats_mv108_and_mv103_below_g05_bar', 'no_gain_over_mv108_and_mv103'),
            )
            self.assertIn(
                v['mv111_contrastive_vs_generic_prompt_verdict'],
                ('contrastive_beats_generic_verifier', 'contrastive_neutral_or_worse_than_generic'),
            )
            self.assertEqual(v['mv111_target_para_hit_verdict'], 'target_para_hit_ge_80pct')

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
            diff_mv108_override: dict | None = None,
            diff_mv103_override: dict | None = None,
            diff_fun_override: dict | None = None,
            hit_q4: object = 0.75,
            hit_q38: object = 0.70,
        ) -> dict:
            arms = {a: _arm() for a in mv111.PRIMARY_PLACEMENT_ARMS}
            if arm_override:
                arms.update(arm_override)
            diffs_mv108 = {f'{a}_minus_two_layer_mv102_qwen2m_oof': _diff() for a in mv111.PRIMARY_PLACEMENT_ARMS}
            if diff_mv108_override:
                diffs_mv108.update(diff_mv108_override)
            diffs_mv103 = {f'{a}_minus_two_layer_mv99_qwen2m_oof': _diff() for a in mv111.PRIMARY_PLACEMENT_ARMS}
            if diff_mv103_override:
                diffs_mv103.update(diff_mv103_override)
            diffs_fun = {f'{a}_minus_mv108_mv102_funnel_2m_qwen': _diff() for a in mv111.PRIMARY_PLACEMENT_ARMS}
            if diff_fun_override:
                diffs_fun.update(diff_fun_override)
            return {
                'arms': arms,
                'paired_diffs_vs_mv108_two_layer': diffs_mv108,
                'paired_diffs_vs_mv103_two_layer': diffs_mv103,
                'paired_diffs_vs_mv108_funnel': diffs_fun,
                'target_paragraph_hit_rate': {
                    'contrastive_qwen4_35b': {'detected_positives': {'rate': hit_q4}},
                    'contrastive_qwen38_27b': {'detected_positives': {'rate': hit_q38}},
                },
            }

        # 1. All neutral / negative
        v0 = mv111.evaluate_verdicts(_make_part_a())
        self.assertEqual(v0['mv111_placement_g05_rescue_verdict'], 'no_gain_over_mv108_and_mv103')
        self.assertEqual(v0['mv111_contrastive_vs_generic_prompt_verdict'], 'contrastive_neutral_or_worse_than_generic')
        self.assertEqual(v0['mv111_target_para_hit_verdict'], 'target_para_hit_below_80pct')

        # 2. Beating only ONE of MV-108 or MV-103 does NOT trigger beats_mv108_and_mv103_below_g05_bar
        v_one = mv111.evaluate_verdicts(_make_part_a(
            diff_mv108_override={'two_layer_contrastive_2m_oof_minus_two_layer_mv102_qwen2m_oof': _diff(pr_lo=0.02)},
        ))
        self.assertEqual(v_one['mv111_placement_g05_rescue_verdict'], 'no_gain_over_mv108_and_mv103')
        self.assertEqual(v_one['mv111_contrastive_vs_generic_prompt_verdict'], 'contrastive_beats_generic_verifier')

        # 3. Beating BOTH MV-108 and MV-103 via delta_pr_auc triggers beats_mv108_and_mv103_below_g05_bar
        v_both_pr = mv111.evaluate_verdicts(_make_part_a(
            diff_mv108_override={'two_layer_contrastive_2m_oof_minus_two_layer_mv102_qwen2m_oof': _diff(pr_lo=0.02)},
            diff_mv103_override={'two_layer_contrastive_2m_oof_minus_two_layer_mv99_qwen2m_oof': _diff(pr_lo=0.01)},
            hit_q38=0.80,
        ))
        self.assertEqual(v_both_pr['mv111_placement_g05_rescue_verdict'], 'beats_mv108_and_mv103_below_g05_bar')
        self.assertEqual(v_both_pr['mv111_target_para_hit_verdict'], 'target_para_hit_ge_80pct')

        # 4. Beating BOTH via delta_recall_at_1ff + funnel contrastive_beats_generic_verifier
        v_both_r1 = mv111.evaluate_verdicts(_make_part_a(
            diff_mv108_override={'contrastive_funnel_2m_qwen_minus_two_layer_mv102_qwen2m_oof': _diff(r1_lo=0.03)},
            diff_mv103_override={'contrastive_funnel_2m_qwen_minus_two_layer_mv99_qwen2m_oof': _diff(r1_lo=0.02)},
            diff_fun_override={'contrastive_funnel_2m_qwen_minus_mv108_mv102_funnel_2m_qwen': _diff(pr_lo=0.01)},
        ))
        self.assertEqual(v_both_r1['mv111_placement_g05_rescue_verdict'], 'beats_mv108_and_mv103_below_g05_bar')
        self.assertEqual(v_both_r1['mv111_contrastive_vs_generic_prompt_verdict'], 'contrastive_beats_generic_verifier')

        # 5. Rescues placement to G-05 bar
        v_g05 = mv111.evaluate_verdicts(_make_part_a(
            arm_override={'two_layer_combined_generic_plus_contrastive_oof': _arm(p50=0.72, r50=0.51, ff50=0.95)},
        ))
        self.assertEqual(v_g05['mv111_placement_g05_rescue_verdict'], 'rescues_placement_to_g05_bar')

        # 6. Fail-closed on None / NaN / inf / -inf / bool (True must NOT count as 1.0!)
        for bad in (None, float('nan'), float('inf'), float('-inf'), True, False):
            vb = mv111.evaluate_verdicts(_make_part_a(
                arm_override={'two_layer_contrastive_2m_oof': _arm(p50=bad, r50=bad, ff50=bad)},
                diff_mv108_override={'two_layer_contrastive_2m_oof_minus_two_layer_mv102_qwen2m_oof': _diff(pr_lo=bad, r1_lo=bad)},
                diff_mv103_override={'two_layer_contrastive_2m_oof_minus_two_layer_mv99_qwen2m_oof': _diff(pr_lo=bad, r1_lo=bad)},
                diff_fun_override={'contrastive_funnel_2m_qwen_minus_mv108_mv102_funnel_2m_qwen': _diff(pr_lo=bad, r1_lo=bad)},
                hit_q4=bad,
                hit_q38=bad,
            ))
            self.assertEqual(vb['mv111_placement_g05_rescue_verdict'], 'no_gain_over_mv108_and_mv103')
            self.assertEqual(vb['mv111_contrastive_vs_generic_prompt_verdict'], 'contrastive_neutral_or_worse_than_generic')
            self.assertEqual(vb['mv111_target_para_hit_verdict'], 'target_para_hit_below_80pct')

    def test_build_contrastive_json_schema_per_item_enum_and_validation(self) -> None:
        # Module constant remains intact for backward compatibility
        self.assertEqual(
            mv111.CONTRASTIVE_JSON_SCHEMA['schema']['properties']['best_alt_para_idx'],
            {'type': 'integer', 'minimum': -1},
        )

        # Valid (n_paragraphs, target_para_idx) cases including the A533 shape (19, 14)
        for n_paras, t_idx in ((2, 0), (2, 1), (3, 1), (19, 14)):
            sc = mv111.build_contrastive_json_schema(n_paras, t_idx)
            expected_enum = [-1] + [i for i in range(n_paras) if i != t_idx]
            prop = sc['schema']['properties']['best_alt_para_idx']
            self.assertEqual(prop, {'type': 'integer', 'enum': expected_enum})
            self.assertNotIn(t_idx, prop['enum'])
            self.assertIn(-1, prop['enum'])
            self.assertNotIn(n_paras, prop['enum'])
            # Fresh copy: mutating returned schema must not mutate module constant
            prop['enum'].append(999)
            self.assertEqual(
                mv111.CONTRASTIVE_JSON_SCHEMA['schema']['properties']['best_alt_para_idx'],
                {'type': 'integer', 'minimum': -1},
            )

        # Invalid inputs fail closed with ValueError
        for bad_n, bad_t in (
            (1, 0),
            (0, 0),
            (-2, 0),
            (3, -1),
            (3, 3),
            (3, 10),
            (True, 0),
            (3, False),
            (3, True),
        ):
            with self.assertRaises(ValueError, msg=f'should reject ({bad_n!r}, {bad_t!r})'):
                mv111.build_contrastive_json_schema(bad_n, bad_t)  # type: ignore[arg-type]

    def test_verify_sends_per_item_enum_schema_for_smoke_and_funnel_items(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv111_fixture(Path(td))
            mv111.freeze(**_common_kwargs(fx))
            funnel_items = fx['manifest108']['part_a']['funnel_items']
            smoke_items = mv111._synthetic_smoke_items()
            expected_items = list(smoke_items) + list(funnel_items)

            def _handler(_req_idx: int, body: dict):
                enum_vals = body['response_format']['json_schema']['schema']['properties']['best_alt_para_idx']['enum']
                alt_p = enum_vals[1] if len(enum_vals) > 1 else -1
                payload = {
                    'current_para_fit': 4,
                    'best_alt_para_idx': alt_p,
                    'best_alt_para_fit': 6,
                    'removal_improves_current_para': 5,
                    'misplaced_flag': False,
                    'reason_code': mv111.CONTRASTIVE_REASON_CODES[0],
                }
                return 200, {'choices': [{'message': {'content': json.dumps(payload)}, 'finish_reason': 'stop'}]}

            server, url, state = _start_fake_llm_server(_handler)
            try:
                summary = mv111.verify(
                    'qwen4_35b',
                    **_common_kwargs(fx),
                    base_url=url,
                    model='c0.qwen4-35b-a3b-iq4',
                    allow_loopback_test=True,
                    backoff_base=0.0,
                )
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(summary['items_ok'], len(funnel_items))
            self.assertEqual(len(state['requests']), len(expected_items))
            for req, item in zip(state['requests'], expected_items):
                n_p = int(item['n_paragraphs'])
                t_p = int(item['target_para_idx'])
                expected_enum = [-1] + [i for i in range(n_p) if i != t_p]
                sent_prop = req['body']['response_format']['json_schema']['schema']['properties']['best_alt_para_idx']
                self.assertEqual(sent_prop, {'type': 'integer', 'enum': expected_enum})

    def test_amendment1_freeze_and_verify_freeze_prefix_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _build_synthetic_mv111_fixture(Path(td), opaque_bytes_for_blindness=True)
            out_dir = fx['mv111_out']
            out_dir.mkdir(parents=True, exist_ok=True)

            # Populate opaque non-JSON bytes to prove strict raw-byte hashing (0 JSON/JSONL parsing, 0 np.load)
            superseded_bytes = b'\x00\xffOPAQUE_FREEZE_SUPERSEDED_A533'
            q38_jsonl_bytes = b'\x00\xffOPAQUE_QWEN38_JSONL_989_OK\n'
            q38_sum_bytes = b'\x00\xffOPAQUE_QWEN38_SUMMARY'
            q4_sum_bytes = b'\x00\xffOPAQUE_QWEN4_SUMMARY_PRE_AMEND'
            q4_prefix_bytes = b'\x00\xffOPAQUE_QWEN4_JSONL_988_OK_1_ERR\n'

            (out_dir / 'freeze-superseded-a533.json').write_bytes(superseded_bytes)
            (out_dir / 'contrastive_qwen38_27b.jsonl').write_bytes(q38_jsonl_bytes)
            (out_dir / 'verify_summary_qwen38_27b.json').write_bytes(q38_sum_bytes)
            (out_dir / 'verify_summary_qwen4_35b_pre_amendment.json').write_bytes(q4_sum_bytes)
            (out_dir / 'verify_summary_qwen4_35b.json').write_bytes(q4_sum_bytes)
            (out_dir / 'contrastive_qwen4_35b.jsonl').write_bytes(q4_prefix_bytes)

            exp_am1 = {
                'intact_sha256': {
                    'freeze-superseded-a533.json': _sha256_file(out_dir / 'freeze-superseded-a533.json'),
                    'contrastive_qwen38_27b.jsonl': _sha256_file(out_dir / 'contrastive_qwen38_27b.jsonl'),
                    'verify_summary_qwen38_27b.json': _sha256_file(out_dir / 'verify_summary_qwen38_27b.json'),
                    'verify_summary_qwen4_35b_pre_amendment.json': _sha256_file(
                        out_dir / 'verify_summary_qwen4_35b_pre_amendment.json'
                    ),
                },
                'prefix': {
                    'file': 'contrastive_qwen4_35b.jsonl',
                    'n_bytes': len(q4_prefix_bytes),
                    'prefix_sha256': _sha256_file(out_dir / 'contrastive_qwen4_35b.jsonl'),
                },
            }

            # Refuse amendment_1 freeze if evaluate output results.json already exists
            (out_dir / 'results.json').write_bytes(b'{}')
            with self.assertRaises(SystemExit):
                mv111.freeze(**_common_kwargs(fx), amendment_1=True, expected_amendment1=exp_am1)
            (out_dir / 'results.json').unlink()

            with mock.patch.object(np, 'load', side_effect=AssertionError('np.load forbidden in Step 1')):
                frz = mv111.freeze(**_common_kwargs(fx), amendment_1=True, expected_amendment1=exp_am1)
                ver = mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=False)

            self.assertTrue(ver['ok'])
            self.assertIs(frz['step2_run'], False)
            self.assertEqual(frz['requests_sent'], 0)
            self.assertIn('amendment_1', frz)
            self.assertEqual(frz['amendment_1']['preserved_prefix']['n_bytes'], len(q4_prefix_bytes))
            self.assertEqual(
                frz['amendment_1']['preserved_prefix']['prefix_sha256'],
                exp_am1['prefix']['prefix_sha256'],
            )
            self.assertEqual(frz['amendment_1']['preserved_intact_sha256'], exp_am1['intact_sha256'])

            # Appending 1 new resumed ok JSONL line to contrastive_qwen4_35b.jsonl:
            # fails when allow_step2_outputs=False, passes when allow_step2_outputs=True
            resumed_line = b'{"item_id": "resumed_1", "status": "ok"}\n'
            (out_dir / 'contrastive_qwen4_35b.jsonl').write_bytes(q4_prefix_bytes + resumed_line)
            (out_dir / 'verify_summary_qwen4_35b.json').write_bytes(b'{"items_ok": 1, "items_failed": 0}\n')
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=False)
            ver_step2 = mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)
            self.assertTrue(ver_step2['ok'])

            # Mutating any byte in the preserved prefix fails closed even when allow_step2_outputs=True
            mutated_prefix = b'\x01' + q4_prefix_bytes[1:] + resumed_line
            (out_dir / 'contrastive_qwen4_35b.jsonl').write_bytes(mutated_prefix)
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)

            # Truncating below n_bytes fails closed
            (out_dir / 'contrastive_qwen4_35b.jsonl').write_bytes(q4_prefix_bytes[:-1])
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)

            # Restore valid qwen4_35b, then mutate preserved qwen38_27b -> fails closed
            (out_dir / 'contrastive_qwen4_35b.jsonl').write_bytes(q4_prefix_bytes + resumed_line)
            (out_dir / 'contrastive_qwen38_27b.jsonl').write_bytes(b'TAMPERED' + q38_jsonl_bytes[8:])
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)

            # Restore qwen38_27b, then mutate freeze-superseded-a533.json -> fails closed
            (out_dir / 'contrastive_qwen38_27b.jsonl').write_bytes(q38_jsonl_bytes)
            (out_dir / 'freeze-superseded-a533.json').write_bytes(b'TAMPERED' + superseded_bytes[8:])
            with self.assertRaises(SystemExit):
                mv111.verify_freeze(**_common_kwargs(fx), allow_step2_outputs=True)


if __name__ == '__main__':
    unittest.main()
