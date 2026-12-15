"""Offline unit tests for experiments.d112_v3_runner (MV-67 Step 2, D-112 v3).

Runs completely offline with 0 skips on synthetic fixtures and a loopback HTTP mock server.
Covers:
1. Freeze & preregistration hash verification refusal on tampered files.
2. F2: Direct unit tests of `_check_local_endpoint` (rejecting non-local/cloud URLs, bad schemes,
   wrong gateway port) and `check_dual_local_config` / `LocalClient` guards (`provider`, `base_url`,
   `price`, `cap_usd`, invalid model alias, same-card readers) bypassing freeze-hash mismatch.
3. F1: Strict partial-parse handling — a chunk with any unanswered/None sentence stays
   `status='partial'`, is retried up to `MAX_PARSE_ATTEMPTS`, is NEVER silently promoted to
   `status='ok'`, is eligible for retry on resume, and is tracked separately from `ok` and
   full `error` chunks in both `label_reader` and `run_report`.
4. `GQ_LEASE_ID` / `GQ_LEASE` environment variable recording in journal headers, job entries,
   `label_reader` summary, and `report.json`.
5. Monitoring of `prompt_tokens`, `prompt_bytes`, `finish_reason`, and `cut` (`finish_reason='length'`).
6. End-to-end `label A`/`B` and `report` on synthetic 8-role + 9-mark fixtures: Own-Work,
   Limitation-Priority, Background-Exclusion & Causal-Link, and Positive-Threshold Calibration
   prompts sent verbatim, transient HTTP retry, resumable append-only journal idempotency,
   deterministic whole-document 95% bootstrap CIs (2,000 draws, seed 67001), `outside`
   decomposition, relabel self-agreement, confusion matrix, streaming `table.jsonl`, and zero
   private corpus text / doc IDs on stdout or in journals.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import socketserver
import tempfile
import threading
import unittest
from unittest import mock

from experiments import d112_v3_runner as runner
from experiments import d112_v3_scheme as v3


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_freeze(root: Path) -> tuple[Path, dict[str, str], Path, str]:
    """Create a tiny self-consistent MV-67 Step 1 freeze (3 synthetic docs, 3 sections, 9 sentences)."""
    scheme = v3.build_v3_scheme()
    config = v3.build_config()
    for r in config['readers']:
        r['roles_a_request'] = 3
        r['marks_a_request'] = 3
        r['timeout'] = 10

    sections_rows = [
        {
            'doc': 'PRIVATE_DOC_ALPHA_999',
            'section': 'sec-alpha-1',
            'area': 'area_one',
            'use': 'main',
            'heading': 'Alpha Heading',
            'paragraphs': [
                {
                    'text': 'SECRET_CORPUS_PHRASE_A1. SECRET_CORPUS_PHRASE_A2. SECRET_CORPUS_PHRASE_A3.',
                    'frame': [
                        'SECRET_CORPUS_PHRASE_A1.',
                        'SECRET_CORPUS_PHRASE_A2.',
                        'SECRET_CORPUS_PHRASE_A3.',
                    ],
                }
            ],
            'stretch': [0, 3],
        },
        {
            'doc': 'PRIVATE_DOC_BETA_888',
            'section': 'sec-beta-1',
            'area': 'area_one',
            'use': 'main',
            'heading': 'Beta Heading',
            'paragraphs': [
                {
                    'text': 'SECRET_CORPUS_PHRASE_B1. SECRET_CORPUS_PHRASE_B2. SECRET_CORPUS_PHRASE_B3.',
                    'frame': [
                        'SECRET_CORPUS_PHRASE_B1.',
                        'SECRET_CORPUS_PHRASE_B2.',
                        'SECRET_CORPUS_PHRASE_B3.',
                    ],
                }
            ],
            'stretch': [0, 3],
        },
        {
            'doc': 'PRIVATE_DOC_GAMMA_777',
            'section': 'sec-gamma-1',
            'area': 'area_two',
            'use': 'main',
            'heading': 'Gamma Heading',
            'paragraphs': [
                {
                    'text': 'SECRET_CORPUS_PHRASE_C1. SECRET_CORPUS_PHRASE_C2. SECRET_CORPUS_PHRASE_C3.',
                    'frame': [
                        'SECRET_CORPUS_PHRASE_C1.',
                        'SECRET_CORPUS_PHRASE_C2.',
                        'SECRET_CORPUS_PHRASE_C3.',
                    ],
                }
            ],
            'stretch': [0, 3],
        },
    ]

    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)

    scheme_path = root / 'scheme.json'
    config_path = root / 'config.json'
    sections_path = root / 'sections.jsonl'

    scheme_path.write_text(json.dumps(scheme, indent=2) + '\n', encoding='utf-8')
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    sections_path.write_text('\n'.join(json.dumps(r) for r in sections_rows) + '\n', encoding='utf-8')

    plan_obj, plan_sha = v3._plan_step2(scheme_path, config_path, sections_path, run_dir)
    freeze_obj = {
        'row': 'MV-67-step1',
        'decision': 'D-112',
        'version': 'v3',
        'model_requests_sent': 0,
        'sha256': {
            'scheme.json': _sha256(scheme_path),
            'config.json': _sha256(config_path),
            'sections.jsonl': _sha256(sections_path),
            'plan.json': plan_sha,
        },
        'population': plan_obj['population'],
        'readers': plan_obj['readers'],
        'gates': config['gates'],
        'step2_contract': config['step2_contract'],
        'first_requests': plan_obj['first_requests'],
    }
    freeze_path = root / 'freeze.json'
    freeze_path.write_text(json.dumps(freeze_obj, indent=2) + '\n', encoding='utf-8')

    hashes = {
        'scheme.json': _sha256(scheme_path),
        'config.json': _sha256(config_path),
        'sections.jsonl': _sha256(sections_path),
        'run/plan.json': plan_sha,
        'freeze.json': _sha256(freeze_path),
    }

    prereg_path = root / 'prereg.json'
    prereg_obj = {
        'row': 'MV-67',
        'sha256': {
            'scheme.json': hashes['scheme.json'],
            'config.json': hashes['config.json'],
            'sections.jsonl': hashes['sections.jsonl'],
            'plan.json': hashes['run/plan.json'],
            'freeze.json': hashes['freeze.json'],
        },
    }
    prereg_path.write_text(json.dumps(prereg_obj, indent=2) + '\n', encoding='utf-8')
    prereg_sha = _sha256(prereg_path)

    return root, hashes, prereg_path, prereg_sha


class _MockLlamaSwap:
    """Thread-safe loopback mock server emulating llama-swap."""

    def __init__(
        self,
        *,
        fail_first_chat: int = 0,
        partial_role_phrase: str | None = None,
        error_role_phrase: str | None = None,
        cut_role_phrase: str | None = None,
    ):
        self.fail_first_chat = fail_first_chat
        self.partial_role_phrase = partial_role_phrase
        self.error_role_phrase = error_role_phrase
        self.cut_role_phrase = cut_role_phrase
        self.chat_calls = 0
        self.calls_per_phrase: dict[str, int] = {}
        self.prompts_seen: list[str] = []
        self.models_seen: list[str] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == '/v1/models':
                    body = {
                        'object': 'list',
                        'data': [
                            {'id': 'c0.gemma-26b', 'object': 'model'},
                            {'id': 'c2.qwen3.8-27b-hq', 'object': 'model'},
                        ],
                    }
                    self._send_json(200, body)
                elif self.path.startswith('/upstream/') and self.path.endswith('/v1/models'):
                    alias = self.path[len('/upstream/'):-len('/v1/models')]
                    body = {
                        'object': 'list',
                        'data': [{'id': alias, 'max_model_len': 32768}],
                    }
                    self._send_json(200, body)
                else:
                    self._send_json(404, {'error': 'not found'})

            def do_POST(self):
                if self.path != '/v1/chat/completions':
                    self._send_json(404, {'error': 'not found'})
                    return
                length = int(self.headers.get('Content-Length', '0'))
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
                model = payload['model']
                prompt = payload['messages'][0]['content']
                with parent._lock:
                    parent.chat_calls += 1
                    call_no = parent.chat_calls
                    parent.prompts_seen.append(prompt)
                    parent.models_seen.append(model)
                    should_fail = call_no <= parent.fail_first_chat
                    for key_phrase in (parent.partial_role_phrase, parent.error_role_phrase):
                        if key_phrase and key_phrase in prompt and 'Inventory (role name: operational definition):' in prompt:
                            parent.calls_per_phrase[key_phrase] = parent.calls_per_phrase.get(key_phrase, 0) + 1
                if should_fail:
                    self._send_json(503, {'error': 'transient upstream error'})
                    return

                finish_reason = 'stop'
                is_role = 'Inventory (role name: operational definition):' in prompt
                if is_role and parent.error_role_phrase and parent.error_role_phrase in prompt:
                    reply = 'unparseable garbage with no numbered lines'
                elif is_role and parent.partial_role_phrase and parent.partial_role_phrase in prompt:
                    # Only 2 of 3 sentences answered -> sentence 3 is None (partial parse!)
                    reply = '1. describe_method_or_procedure\n2. report_finding_or_observation'
                elif is_role:
                    if parent.cut_role_phrase and parent.cut_role_phrase in prompt:
                        finish_reason = 'length'
                    if model == 'c0.gemma-26b':
                        reply = (
                            '<think>reasoning</think>\n'
                            '1. describe_method_or_procedure\n'
                            '2. report_finding_or_observation\n'
                            '3. other'
                        )
                    else:
                        reply = (
                            '1. describe_method_or_procedure\n'
                            '2. report_finding_or_observation\n'
                            '3. provide_background_or_context'
                        )
                else:
                    if 'value, quality, desirability' in prompt.lower():
                        reply = '1. no\n2. yes\n3. no'
                    elif 'epistemic certainty' in prompt.lower():
                        reply = '1. yes\n2. no\n3. no'
                    else:
                        reply = '1. yes\n2. no\n3. no'

                self._send_json(200, {
                    'id': f'chatcmpl-{call_no}',
                    'model': model,
                    'choices': [
                        {
                            'index': 0,
                            'message': {'role': 'assistant', 'content': reply},
                            'finish_reason': finish_reason,
                        }
                    ],
                    'usage': {'prompt_tokens': 240, 'completion_tokens': 30},
                })

            def _send_json(self, code: int, obj: dict):
                raw = json.dumps(obj).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = socketserver.TCPServer(('127.0.0.1', 0), Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f'http://127.0.0.1:{self.port}'
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._httpd.shutdown()
        self._httpd.server_close()


class TestD112V3Runner(unittest.TestCase):
    # --- Freeze & preregistration hash verification ---

    def test_verify_freeze_refuses_tampered_file_and_prereg(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes, prereg_path, prereg_sha = _make_synthetic_freeze(Path(tmp) / 'mv67')
            runner.verify_freeze(
                out_dir,
                expected_hashes=hashes,
                prereg_path=prereg_path,
                expected_prereg_sha256=prereg_sha,
            )

            # Tamper with preregistration file
            orig_prereg = prereg_path.read_text(encoding='utf-8')
            prereg_path.write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                runner.verify_freeze(
                    out_dir,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                )
            self.assertIn('preregistration', str(ctx.exception).lower())
            prereg_path.write_text(orig_prereg, encoding='utf-8')

            # Tamper with scheme.json
            (out_dir / 'scheme.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                runner.verify_freeze(
                    out_dir,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                )
            self.assertIn('freeze hash mismatch', str(ctx.exception).lower())

    # --- F2: Direct unit tests of endpoint, provider, alias, base_url, price, cap_usd guards ---

    def test_f2_check_local_endpoint_guards(self):
        # Allowed loopback and local gateway
        ep_loop = runner._check_local_endpoint('http://127.0.0.1:19292')
        self.assertEqual(ep_loop['host'], '127.0.0.1')
        self.assertFalse(ep_loop['is_gateway'])

        ep_gw = runner._check_local_endpoint('http://192.168.0.94:9292/v1')
        self.assertEqual(ep_gw['host'], '192.168.0.94')
        self.assertTrue(ep_gw['is_gateway'])
        self.assertEqual(ep_gw['v1'], 'http://192.168.0.94:9292/v1')

        # Refuses cloud/remote hosts
        for bad_url in (
            'https://api.openai.com/v1',
            'https://api.deepseek.com/v1',
            'https://api.anthropic.com/v1',
            'http://example.com:9292',
        ):
            with self.assertRaises(SystemExit, msg=f'should refuse {bad_url}') as ctx:
                runner._check_local_endpoint(bad_url)
            self.assertIn('non-local or invalid endpoint', str(ctx.exception).lower())

        # Refuses non-http/https schemes
        with self.assertRaises(SystemExit) as ctx:
            runner._check_local_endpoint('ftp://127.0.0.1:9292')
        self.assertIn('refused', str(ctx.exception).lower())

        # Refuses wrong gateway port
        with self.assertRaises(SystemExit) as ctx:
            runner._check_local_endpoint('http://192.168.0.94:8080')
        self.assertIn('port 9292', str(ctx.exception).lower())

    def test_f2_direct_config_and_alias_guards_bypass_hash_mismatch(self):
        base_cfg = v3.build_config()

        # Non-local provider
        cfg = copy.deepcopy(base_cfg)
        cfg['readers'][0]['provider'] = 'deepseek'
        with self.assertRaises(SystemExit) as ctx:
            v3.check_dual_local_config(cfg)
        self.assertIn('local provider', str(ctx.exception).lower())

        # Non-null base_url
        cfg = copy.deepcopy(base_cfg)
        cfg['readers'][0]['base_url'] = 'https://api.openai.com/v1'
        with self.assertRaises(SystemExit) as ctx:
            v3.check_dual_local_config(cfg)
        self.assertIn('base_url, price, and cap_usd', str(ctx.exception).lower())

        # Non-null price
        cfg = copy.deepcopy(base_cfg)
        cfg['readers'][1]['price'] = {'in': 1.0, 'out': 2.0}
        with self.assertRaises(SystemExit) as ctx:
            v3.check_dual_local_config(cfg)
        self.assertIn('base_url, price, and cap_usd', str(ctx.exception).lower())

        # Non-null cap_usd
        cfg = copy.deepcopy(base_cfg)
        cfg['readers'][1]['cap_usd'] = 5.0
        with self.assertRaises(SystemExit) as ctx:
            v3.check_dual_local_config(cfg)
        self.assertIn('base_url, price, and cap_usd', str(ctx.exception).lower())

        # Invalid model alias (cloud / split / wrong card prefix)
        for bad_alias in ('gpt-4o', 'c0.gemma-26b-split', 'c1.gemma-26b'):
            cfg = copy.deepcopy(base_cfg)
            cfg['readers'][0]['model'] = bad_alias
            with self.assertRaises(SystemExit, msg=f'should refuse {bad_alias}') as ctx:
                v3.check_dual_local_config(cfg)
            self.assertIn('non-split c0. or c2. alias', str(ctx.exception).lower())

        # Same card for both readers (violates c0 + c2 distinct-card rule)
        cfg = copy.deepcopy(base_cfg)
        cfg['readers'][1]['model'] = 'c0.qwen3.8-27b-hq'
        with self.assertRaises(SystemExit) as ctx:
            v3.check_dual_local_config(cfg)
        self.assertIn('independent cards c0 and c2', str(ctx.exception).lower())

        # LocalClient refuses invalid alias directly
        with _MockLlamaSwap() as server:
            client = runner.LocalClient(base_url=server.base_url)
            for bad_alias in ('gpt-4o', 'c0.split-test'):
                with self.assertRaises(SystemExit) as ctx:
                    client.chat(bad_alias, 'hi', max_tokens=16, timeout=5)
                self.assertIn('invalid local alias', str(ctx.exception).lower())

    # --- GQ_LEASE_ID / GQ_LEASE recording ---

    def test_gq_lease_id_and_gq_lease_recorded_in_journals_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes, prereg_path, prereg_sha = _make_synthetic_freeze(Path(tmp) / 'mv67')
            with _MockLlamaSwap() as server:
                # Reader A uses GQ_LEASE (fallback when GQ_LEASE_ID is unset)
                env_a = {'GQ_LEASE': 'lease-a-gq'}
                with mock.patch.dict(os.environ, env_a, clear=False):
                    os.environ.pop('GQ_LEASE_ID', None)
                    res_a = runner.label_reader(
                        'A',
                        out_dir,
                        base_url=server.base_url,
                        expected_hashes=hashes,
                        prereg_path=prereg_path,
                        expected_prereg_sha256=prereg_sha,
                        backoff_base=0.0,
                    )
                self.assertEqual(res_a['lease_id'], 'lease-a-gq')
                latest_a, headers_a = runner._load_journal(out_dir / 'run' / 'requests-A.jsonl')
                self.assertEqual(headers_a[0]['lease_id'], 'lease-a-gq')
                self.assertTrue(all(rec['lease_id'] == 'lease-a-gq' for rec in latest_a.values()))

                # Reader B uses GQ_LEASE_ID (takes precedence over GQ_LEASE)
                env_b = {'GQ_LEASE_ID': 'lease-b-id', 'GQ_LEASE': 'lease-b-fallback'}
                with mock.patch.dict(os.environ, env_b, clear=False):
                    res_b = runner.label_reader(
                        'B',
                        out_dir,
                        base_url=server.base_url,
                        expected_hashes=hashes,
                        prereg_path=prereg_path,
                        expected_prereg_sha256=prereg_sha,
                        backoff_base=0.0,
                    )
                self.assertEqual(res_b['lease_id'], 'lease-b-id')
                latest_b, headers_b = runner._load_journal(out_dir / 'run' / 'requests-B.jsonl')
                self.assertEqual(headers_b[0]['lease_id'], 'lease-b-id')
                self.assertTrue(all(rec['lease_id'] == 'lease-b-id' for rec in latest_b.values()))

            rep = runner.run_report(
                out_dir,
                expected_hashes=hashes,
                prereg_path=prereg_path,
                expected_prereg_sha256=prereg_sha,
            )
            self.assertEqual(rep['requests']['A']['lease_ids'], ['lease-a-gq'])
            self.assertEqual(rep['requests']['B']['lease_ids'], ['lease-b-id'])

    # --- F1: Strict partial-parse handling & retry ---

    def test_f1_partial_parse_never_promoted_to_ok_and_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes, prereg_path, prereg_sha = _make_synthetic_freeze(Path(tmp) / 'mv67')
            # Alpha chunk returns partial (2/3 parsed), Beta chunk returns unparseable (0/3)
            with _MockLlamaSwap(
                partial_role_phrase='SECRET_CORPUS_PHRASE_A1',
                error_role_phrase='SECRET_CORPUS_PHRASE_B1',
            ) as server:
                res = runner.label_reader(
                    'A',
                    out_dir,
                    base_url=server.base_url,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                    backoff_base=0.0,
                )

                # Partial chunk retried up to MAX_PARSE_ATTEMPTS (label + possibly relabel if drawn)
                self.assertGreaterEqual(
                    server.calls_per_phrase.get('SECRET_CORPUS_PHRASE_A1', 0),
                    runner.MAX_PARSE_ATTEMPTS,
                )
                self.assertGreaterEqual(
                    server.calls_per_phrase.get('SECRET_CORPUS_PHRASE_B1', 0),
                    runner.MAX_PARSE_ATTEMPTS,
                )

                # Separate ok / partial / errors counts
                self.assertGreaterEqual(res['partial'], 1)
                self.assertGreaterEqual(res['errors'], 1)
                self.assertEqual(res['completed'] + res['partial'] + res['errors'], res['total_jobs'])

                # Inspect journal directly: Alpha label:roles:0 MUST be status='partial' (NEVER 'ok')
                latest, _ = runner._load_journal(out_dir / 'run' / 'requests-A.jsonl')
                alpha_rec = latest['label:roles:0']
                self.assertEqual(alpha_rec['status'], 'partial')
                self.assertEqual(alpha_rec['unanswered'], 1)
                self.assertEqual(alpha_rec['attempts'], runner.MAX_PARSE_ATTEMPTS)
                self.assertEqual(alpha_rec['labels'][2], None)
                self.assertIsNotNone(alpha_rec['labels'][0])

                beta_rec = latest['label:roles:1']
                self.assertEqual(beta_rec['status'], 'error')
                self.assertEqual(beta_rec['unanswered'], 3)
                self.assertEqual(beta_rec['attempts'], runner.MAX_PARSE_ATTEMPTS)

            # On resume with a healthy server, partial and error chunks ARE retried and recover to 'ok'
            with _MockLlamaSwap() as healthy_server:
                res_resume = runner.label_reader(
                    'A',
                    out_dir,
                    base_url=healthy_server.base_url,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                    backoff_base=0.0,
                )
                self.assertEqual(res_resume['partial'], 0)
                self.assertEqual(res_resume['errors'], 0)
                self.assertEqual(res_resume['completed'], res_resume['total_jobs'])
                self.assertEqual(healthy_server.chat_calls, res['partial'] + res['errors'])

                latest_after, _ = runner._load_journal(out_dir / 'run' / 'requests-A.jsonl')
                self.assertEqual(latest_after['label:roles:0']['status'], 'ok')
                self.assertEqual(latest_after['label:roles:0']['unanswered'], 0)

    def test_f1_report_tracks_ok_partial_error_and_cut_counts_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes, prereg_path, prereg_sha = _make_synthetic_freeze(Path(tmp) / 'mv67')
            with _MockLlamaSwap(
                partial_role_phrase='SECRET_CORPUS_PHRASE_A1',
                error_role_phrase='SECRET_CORPUS_PHRASE_B1',
                cut_role_phrase='SECRET_CORPUS_PHRASE_C1',
            ) as server:
                runner.label_reader(
                    'A',
                    out_dir,
                    base_url=server.base_url,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                    backoff_base=0.0,
                )
            with _MockLlamaSwap() as clean_server:
                runner.label_reader(
                    'B',
                    out_dir,
                    base_url=clean_server.base_url,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                    backoff_base=0.0,
                )

            rep = runner.run_report(
                out_dir,
                expected_hashes=hashes,
                prereg_path=prereg_path,
                expected_prereg_sha256=prereg_sha,
            )
            req_a = rep['requests']['A']
            req_b = rep['requests']['B']
            self.assertGreaterEqual(req_a['partial'], 1)
            self.assertGreaterEqual(req_a['errors'], 1)
            self.assertEqual(req_a['ok'] + req_a['partial'] + req_a['errors'], req_a['total_jobs'])
            self.assertGreaterEqual(req_a['cut_count'], 1)
            self.assertEqual(req_a['max_prompt_tokens'], 240)
            self.assertGreater(req_a['max_prompt_bytes'], 0)
            self.assertEqual(req_b['partial'], 0)
            self.assertEqual(req_b['errors'], 0)
            self.assertEqual(req_b['cut_count'], 0)

    # --- End-to-end label + report + privacy + deterministic bootstrap ---

    def test_end_to_end_label_report_prompts_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes, prereg_path, prereg_sha = _make_synthetic_freeze(Path(tmp) / 'mv67')
            with _MockLlamaSwap(fail_first_chat=2) as server:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    res_a = runner.label_reader(
                        'A',
                        out_dir,
                        base_url=server.base_url,
                        expected_hashes=hashes,
                        prereg_path=prereg_path,
                        expected_prereg_sha256=prereg_sha,
                        backoff_base=0.0,
                    )
                stdout_text = buf.getvalue()
                self.assertNotIn('SECRET_CORPUS_PHRASE', stdout_text)
                self.assertNotIn('PRIVATE_DOC_', stdout_text)
                self.assertEqual(res_a['reader'], 'A')
                self.assertEqual(res_a['model'], 'c0.gemma-26b')
                self.assertEqual(res_a['completed'], res_a['total_jobs'])
                self.assertEqual(res_a['partial'], 0)
                self.assertEqual(res_a['errors'], 0)

                # Verify D-112 v3 prompt features were sent verbatim
                self.assertTrue(any('Own-Work vs Prior/General-Knowledge Decision Rule' in p for p in server.prompts_seen))
                self.assertTrue(any('Limitation-Priority Rule' in p for p in server.prompts_seen))
                self.assertTrue(any('Background-Exclusion & Causal-Link Rule' in p for p in server.prompts_seen))
                self.assertTrue(any('Positive-Threshold Calibration & Strict Exclusion Rules:' in p for p in server.prompts_seen))
                self.assertTrue(any('Near-miss examples (do NOT confuse these):' in p for p in server.prompts_seen))

                # Idempotent resume (0 new calls when all ok)
                calls_before = server.chat_calls
                res_a_again = runner.label_reader(
                    'A',
                    out_dir,
                    base_url=server.base_url,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                    backoff_base=0.0,
                )
                self.assertEqual(server.chat_calls, calls_before)
                self.assertEqual(res_a_again['skipped_existing'], res_a['total_jobs'])

                # Journal privacy
                journal_a = (out_dir / 'run' / 'requests-A.jsonl').read_text(encoding='utf-8')
                self.assertNotIn('SECRET_CORPUS_PHRASE', journal_a)
                self.assertNotIn('PRIVATE_DOC_', journal_a)

                # Reader B on c2
                res_b = runner.label_reader(
                    'B',
                    out_dir,
                    base_url=server.base_url,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                    backoff_base=0.0,
                )
                self.assertEqual(res_b['reader'], 'B')
                self.assertEqual(res_b['model'], 'c2.qwen3.8-27b-hq')
                self.assertEqual(res_b['completed'], res_b['total_jobs'])
                self.assertEqual(res_b['partial'], 0)
                self.assertEqual(res_b['errors'], 0)

            buf_rep = io.StringIO()
            with contextlib.redirect_stdout(buf_rep):
                rep1 = runner.run_report(
                    out_dir,
                    expected_hashes=hashes,
                    prereg_path=prereg_path,
                    expected_prereg_sha256=prereg_sha,
                )
            self.assertNotIn('SECRET_CORPUS_PHRASE', buf_rep.getvalue())
            self.assertNotIn('PRIVATE_DOC_', buf_rep.getvalue())

            # Deterministic bootstrap CIs (2,000 draws, seed 67001)
            rep2 = runner.run_report(
                out_dir,
                expected_hashes=hashes,
                prereg_path=prereg_path,
                expected_prereg_sha256=prereg_sha,
            )
            self.assertEqual(rep1['overall_role_kappa'], rep2['overall_role_kappa'])
            self.assertEqual(rep1['roles'], rep2['roles'])
            self.assertEqual(rep1['marks'], rep2['marks'])

            self.assertEqual(rep1['row'], 'MV-67-step2')
            self.assertEqual(rep1['version'], 'v3')
            self.assertEqual(rep1['population']['bootstrap_resamples'], 2000)
            self.assertEqual(rep1['population']['bootstrap_seed'], 67001)
            self.assertEqual(len(rep1['roles']), 8)
            self.assertEqual(len(rep1['marks']), 9)
            self.assertAlmostEqual(rep1['outside']['share_A'], 1 / 3, places=4)
            self.assertAlmostEqual(rep1['outside']['share_B'], 0.0, places=4)
            self.assertEqual(rep1['outside']['both_assigned_role'], 6)
            self.assertAlmostEqual(rep1['relabel']['summary']['A']['micro_share'], 1.0, places=6)
            self.assertAlmostEqual(rep1['relabel']['summary']['B']['micro_share'], 1.0, places=6)
            self.assertEqual(rep1['boosted_vs_evaluative']['A']['overlap_count'], 0)
            self.assertEqual(rep1['boosted_vs_evaluative']['B']['overlap_count'], 0)
            self.assertTrue((out_dir / 'run' / 'report.json').is_file())
            self.assertTrue((out_dir / 'run' / 'table.jsonl').is_file())
            table_lines = (out_dir / 'run' / 'table.jsonl').read_text(encoding='utf-8').strip().splitlines()
            self.assertEqual(len(table_lines), 9)


if __name__ == '__main__':
    unittest.main()
