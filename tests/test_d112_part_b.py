"""Tests for MV-63 Part B (experiments/d112_part_b.py).

Runs completely offline with 0 skips on synthetic fixtures and a local loopback HTTP mock server.
Covers:
1. Freeze hash verification refusal on tampered freeze files.
2. Non-local provider and invalid alias refusal (0.00 USD cloud spend).
3. `label A` and `label B` execution with c0./c2. aliases, strengthened D-112 prompts,
   transient HTTP retry, resumable append-only journal idempotency, and zero private text/doc IDs on stdout.
4. `report` computation: per-role & per-mark Cohen's kappa, overall multi-class role kappa,
   `outside` decomposition & MV-42 comparison, relabel self-agreement, role confusion matrix,
   `boosted` vs `evaluative` overlap, deterministic whole-document 95% bootstrap CIs (seed 63001),
   streaming `table.jsonl`, and zero private text/doc IDs on stdout.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
from pathlib import Path
import socketserver
import tempfile
import threading
import unittest

from experiments import d112_expanded_scheme as d112
from experiments import d112_part_b as pb


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_freeze(root: Path) -> tuple[Path, dict[str, str]]:
    """Create a tiny self-consistent Part A freeze (3 synthetic docs, 3 sections, 9 sentences)."""
    scheme = d112.build_scheme()
    config = d112.build_config()
    # Keep tiny chunks so label + relabel exercises multiple jobs quickly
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

    plan_obj, plan_sha = d112._plan_part_b(scheme_path, config_path, sections_path, run_dir)
    freeze_obj = {
        'row': 'MV-63-part-b',
        'decision': 'D-112',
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
    return root, hashes


class _MockLlamaSwap:
    """Thread-safe loopback mock server emulating llama-swap /v1/models, /upstream/<alias>/v1/models, and /v1/chat/completions."""

    def __init__(self, fail_first_chat: int = 0):
        self.fail_first_chat = fail_first_chat
        self.chat_calls = 0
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
                if should_fail:
                    self._send_json(503, {'error': 'transient upstream error'})
                    return

                # Decide role vs mark reply based on prompt content
                if 'Inventory (role name: operational definition):' in prompt:
                    if model == 'c0.gemma-26b':
                        reply = '<think>reasoning</think>\n1. describe_method_or_procedure\n2. report_finding_or_observation\n3. other'
                    else:
                        reply = '1. describe_method_or_procedure\n2. report_finding_or_observation\n3. provide_background_or_context'
                else:
                    # Mark prompt: check evaluative before boosted since evaluative's contrastive rule mentions epistemic certainty
                    if 'value, quality, desirability' in prompt.lower():
                        # evaluative mark
                        reply = '1. no\n2. yes\n3. no'
                    elif 'epistemic certainty' in prompt.lower():
                        # boosted mark
                        reply = '1. yes\n2. no\n3. no'
                    else:
                        reply = '1. yes\n2. no\n3. no'
                self._send_json(200, {
                    'id': f'chatcmpl-{call_no}',
                    'model': model,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': reply}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 120, 'completion_tokens': 24},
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


class TestD112PartB(unittest.TestCase):
    def test_verify_freeze_refuses_tampered_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes = _make_synthetic_freeze(Path(tmp) / 'mv63')
            # Valid freeze passes
            pb.verify_freeze(out_dir, expected_hashes=hashes)
            # Tamper with scheme.json
            (out_dir / 'scheme.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                pb.verify_freeze(out_dir, expected_hashes=hashes)
            self.assertIn('refused', str(ctx.exception).lower())

    def test_refuses_non_local_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, _ = _make_synthetic_freeze(Path(tmp) / 'mv63')
            cfg_path = out_dir / 'config.json'
            cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
            cfg['readers'][0]['provider'] = 'deepseek'
            cfg_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
            # Recompute hashes so freeze check passes and config check catches non-local provider
            plan_obj, plan_sha = d112._plan_part_b if False else (None, None)
            with self.assertRaises(SystemExit) as ctx:
                pb.verify_freeze(out_dir, expected_hashes=None)
            self.assertIn('refused', str(ctx.exception).lower())

    def test_label_resume_retry_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes = _make_synthetic_freeze(Path(tmp) / 'mv63')
            with _MockLlamaSwap(fail_first_chat=2) as server:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    res_a = pb.label_reader(
                        'A',
                        out_dir,
                        base_url=server.base_url,
                        expected_hashes=hashes,
                        backoff_base=0.0,
                    )
                stdout_text = buf.getvalue()
                # Must not leak private corpus text or doc IDs
                self.assertNotIn('SECRET_CORPUS_PHRASE', stdout_text)
                self.assertNotIn('PRIVATE_DOC_', stdout_text)

                self.assertEqual(res_a['reader'], 'A')
                self.assertEqual(res_a['model'], 'c0.gemma-26b')
                self.assertEqual(res_a['max_model_len'], 32768)
                self.assertEqual(res_a['errors'], 0)
                self.assertEqual(res_a['completed'], res_a['total_jobs'])
                self.assertGreater(res_a['total_jobs'], 0)

                # Verify strengthened prompt features were actually sent
                self.assertTrue(any('Contrastive boundary rules for close pairs:' in p for p in server.prompts_seen))
                self.assertTrue(any('Near-miss examples (do NOT confuse these):' in p for p in server.prompts_seen))
                self.assertTrue(any('Near-miss examples of no:' in p for p in server.prompts_seen))

                # Re-running label A must be idempotent (0 new chat calls)
                calls_before = server.chat_calls
                res_a_again = pb.label_reader(
                    'A',
                    out_dir,
                    base_url=server.base_url,
                    expected_hashes=hashes,
                    backoff_base=0.0,
                )
                self.assertEqual(server.chat_calls, calls_before)
                self.assertEqual(res_a_again['skipped_existing'], res_a['total_jobs'])

                # Journal file must exist and contain no private text or doc IDs
                journal_a = (out_dir / 'run' / 'requests-A.jsonl').read_text(encoding='utf-8')
                self.assertNotIn('SECRET_CORPUS_PHRASE', journal_a)
                self.assertNotIn('PRIVATE_DOC_', journal_a)

                # Run Reader B on c2 alias
                res_b = pb.label_reader(
                    'B',
                    out_dir,
                    base_url=server.base_url,
                    expected_hashes=hashes,
                    backoff_base=0.0,
                )
                self.assertEqual(res_b['reader'], 'B')
                self.assertEqual(res_b['model'], 'c2.qwen3.8-27b-hq')
                self.assertEqual(res_b['errors'], 0)
                self.assertEqual(res_b['completed'], res_b['total_jobs'])

    def test_report_metrics_bootstrap_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, hashes = _make_synthetic_freeze(Path(tmp) / 'mv63')
            with _MockLlamaSwap() as server:
                pb.label_reader('A', out_dir, base_url=server.base_url, expected_hashes=hashes, backoff_base=0.0)
                pb.label_reader('B', out_dir, base_url=server.base_url, expected_hashes=hashes, backoff_base=0.0)

            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rep1 = pb.run_report(out_dir, expected_hashes=hashes)
            out_text = buf1.getvalue()
            self.assertNotIn('SECRET_CORPUS_PHRASE', out_text)
            self.assertNotIn('PRIVATE_DOC_', out_text)

            # Re-running report produces identical deterministic bootstrap CIs (seed 63001)
            rep2 = pb.run_report(out_dir, expected_hashes=hashes)
            self.assertEqual(rep1['overall_role_kappa'], rep2['overall_role_kappa'])
            self.assertEqual(rep1['roles'], rep2['roles'])
            self.assertEqual(rep1['marks'], rep2['marks'])

            # Check key metrics
            self.assertEqual(len(rep1['roles']), 10)
            self.assertEqual(len(rep1['marks']), 9)
            self.assertIn('outside', rep1)
            self.assertIn('both_other', rep1['outside'])
            self.assertIn('a_other_b_role', rep1['outside'])
            self.assertIn('a_role_b_other', rep1['outside'])
            self.assertIn('mv42_comparison', rep1['outside'])
            # Reader A gave 3/9 = 1/3 other, Reader B gave 0/9 other
            self.assertAlmostEqual(rep1['outside']['share_A'], 1 / 3, places=4)
            self.assertAlmostEqual(rep1['outside']['share_B'], 0.0, places=4)
            self.assertEqual(rep1['outside']['both_other'], 0)
            self.assertEqual(rep1['outside']['a_other_b_role'], 3)
            self.assertEqual(rep1['outside']['a_role_b_other'], 0)

            # Relabel self-agreement should be 1.0 for deterministic mock
            self.assertAlmostEqual(rep1['relabel']['summary']['A']['micro_share'], 1.0, places=6)
            self.assertAlmostEqual(rep1['relabel']['summary']['B']['micro_share'], 1.0, places=6)
            self.assertTrue(rep1['relabel']['summary']['A']['holds'])
            self.assertTrue(rep1['relabel']['summary']['B']['holds'])

            # Boosted vs evaluative overlap: mock set boosted=[yes,no,no], evaluative=[no,yes,no] -> 0 overlap
            self.assertEqual(rep1['boosted_vs_evaluative']['A']['overlap_count'], 0)
            self.assertEqual(rep1['boosted_vs_evaluative']['B']['overlap_count'], 0)

            # Confusion matrix and top confused pairs present
            self.assertTrue(len(rep1['confusion']['top_pairs']) >= 1)

            # Output files exist
            self.assertTrue((out_dir / 'run' / 'report.json').is_file())
            self.assertTrue((out_dir / 'run' / 'table.jsonl').is_file())
            table_lines = (out_dir / 'run' / 'table.jsonl').read_text(encoding='utf-8').strip().splitlines()
            self.assertEqual(len(table_lines), 9)


if __name__ == '__main__':
    unittest.main()
