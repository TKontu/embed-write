"""D-019 trial opt-in contracts; synthetic data and offline transports only."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import prelabel, g02_generate, g02_notes, trial_provider

GENRE = str(Path(__file__).parent / 'fixtures/genre_synthetic_sections.json')
SENTINEL = 'synthetic-credential-sentinel'
PROVIDERS = (
    ('minimax', 'MINIMAX_API_KEY', 'https://api.minimax.io/v1/chat/completions', 'MiniMax-M3'),
    ('deepseek', 'DEEPSEEK_API_KEY', 'https://api.deepseek.com/chat/completions', 'deepseek-v4-flash'),
)


class TrialProviderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.items = self.root / 'items.jsonl'
        self.items.write_text(json.dumps(dict(sentence_id='s', doc_id='d', section_type='findings',
                                              text='A synthetic sentence.', context='')) + '\n')
        self.notes = self.root / 'notes.jsonl'
        self.notes.write_text(json.dumps(dict(section_id='s', report_id='d',
                                              section_type='findings', notes='A synthetic fact.')) + '\n')
        self.pool = self.root / 'pool.jsonl'
        self.pool.write_text(json.dumps(dict(section_id='p', report_id='p',
                                             section_type='findings', text='Another fact.')) + '\n')
        self.corpus = self.root / 'corpus'
        self.corpus.mkdir()
        for i in range(8):
            (self.corpus / f'{i}.md').write_text('# Findings\n\n' + 'synthetic fact ' * 30)

    def args(self, module, out):
        if module is prelabel:
            return ['--items', str(self.items), '--genre', GENRE, '--out', str(out), '--max-retries', '0']
        if module is g02_generate:
            return ['--notes', str(self.notes), '--pool', str(self.pool), '--out', str(out),
                    '--expected-sections', '1', '--n-candidates', '2']
        return ['--corpus', str(self.corpus), '--genre', GENRE, '--split-seed', '0',
                '--test-fraction', '0.5', '--n', '1', '--out', str(out)]

    def invoke(self, module, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = module.main(args)
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_opt_in_cli_transport_and_trial_records(self):
        for provider, env, url, model in PROVIDERS:
            for module in (prelabel, g02_generate, g02_notes):
                with self.subTest(provider=provider, module=module.__name__):
                    out = self.root / f'{provider}-{module.__name__}.jsonl'
                    requests = []
                    def respond(req, **kwargs):
                        requests.append(req)
                        prompt = json.loads(req.data)['messages'][0]['content']
                        reply = ('alpha' if prompt.startswith('Label') else
                                 '7' if prompt.startswith('Score') else '- synthetic fact')
                        return io.BytesIO(json.dumps({'choices': [{'message': {'content': reply}}]}).encode())
                    opener = mock.Mock()
                    opener.open.side_effect = respond
                    with mock.patch.dict(os.environ, {env: SENTINEL}), \
                            mock.patch('urllib.request.build_opener', return_value=opener):
                        code, stdout, stderr = self.invoke(module, self.args(module, out) + ['--provider', provider])
                    self.assertEqual(code, 0, stderr)
                    self.assertTrue(requests)
                    for req in requests:
                        self.assertEqual(req.full_url, url)
                        self.assertEqual(req.get_header('Authorization'), 'Bearer ' + SENTINEL)
                        self.assertEqual(json.loads(req.data)['model'], model)
                        self.assertNotIn(SENTINEL, req.data.decode())
                    rows = [json.loads(line) for line in out.read_text().splitlines()]
                    self.assertTrue(rows)
                    for row in rows:
                        self.assertIs(row['trial'], True)
                        self.assertEqual(row['provider'], provider)
                        self.assertEqual(row['model'], model)
                    summary = json.loads(stdout.splitlines()[-1])
                    self.assertIs(summary['trial'], True)
                    self.assertEqual(summary['provider'], provider)
                    self.assertNotIn(SENTINEL, stdout + stderr + out.read_text())
                    if module is g02_notes:
                        self.assertIn('--provider ' + provider, stdout)

    def test_missing_credentials_exit_two_without_request_or_output(self):
        for provider, env, _, _ in PROVIDERS:
            for module in (prelabel, g02_generate, g02_notes):
                with self.subTest(provider=provider, module=module.__name__):
                    out = self.root / 'absent.jsonl'
                    with mock.patch.dict(os.environ, {env: ''}), mock.patch('urllib.request.build_opener') as transport:
                        code, stdout, stderr = self.invoke(module, self.args(module, out) + ['--provider', provider])
                    self.assertEqual(code, 2)
                    self.assertIn(env, stderr)
                    transport.assert_not_called()
                    self.assertFalse(out.exists())

    def test_provider_does_not_allow_url_or_model_override(self):
        for module in (prelabel, g02_generate, g02_notes):
            for flag, value in (('--model-url', 'https://example.com/v1'),
                                ('--model-url', 'http://api.minimax.io/v1'),
                                ('--model-name', 'other')):
                with self.subTest(module=module.__name__, flag=flag, value=value):
                    with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}), \
                            mock.patch('urllib.request.build_opener') as transport:
                        code, _, _ = self.invoke(module, self.args(module, self.root / 'out') +
                                                 ['--provider', 'minimax', flag, value])
                    self.assertEqual(code, 2)
                    transport.assert_not_called()

    def test_resume_refuses_local_records_with_same_model_name(self):
        for module in (prelabel, g02_generate, g02_notes):
            out = self.root / (module.__name__ + '.jsonl')
            opener = mock.Mock()
            opener.open.side_effect = lambda *a, **k: io.BytesIO(
                json.dumps({'choices': [{'message': {'content': 'alpha'}}]}).encode())
            with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}), \
                    mock.patch('urllib.request.build_opener', return_value=opener):
                args = self.args(module, out) + ['--provider', 'minimax']
                self.assertEqual(self.invoke(module, args)[0], 0)
                rows = [json.loads(line) for line in out.read_text().splitlines()]
                for row in rows:
                    row.pop('trial')
                    row.pop('provider')
                out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                before = out.read_bytes()
                opener.open.reset_mock()
                code, _, stderr = self.invoke(module, args)
                self.assertEqual(code, 2, stderr)
                opener.open.assert_not_called()
                self.assertEqual(out.read_bytes(), before)

    def test_dotenv_fallback_and_environment_precedence(self):
        path = self.root / '.env'
        path.write_text('export MINIMAX_API_KEY="' + SENTINEL + '"\n')
        with mock.patch.object(trial_provider, '_ENV_FILE', path), \
                mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(trial_provider._key('MINIMAX_API_KEY'), SENTINEL)
            with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': 'environment-sentinel'}):
                self.assertEqual(trial_provider._key('MINIMAX_API_KEY'), 'environment-sentinel')
            with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': ''}):
                with self.assertRaisesRegex(trial_provider.TrialProviderError, 'MINIMAX_API_KEY'):
                    trial_provider.cloud_model('minimax')

    def test_response_and_error_echo_cannot_leak_credential(self):
        for module in (prelabel, g02_generate, g02_notes):
            for failure in (False, True):
                out = self.root / f'{module.__name__}-{failure}.jsonl'
                opener = mock.Mock()
                if failure:
                    opener.open.side_effect = OSError(SENTINEL)
                else:
                    opener.open.side_effect = lambda *a, **k: io.BytesIO(json.dumps(
                        {'choices': [{'message': {'content': SENTINEL}}]}).encode())
                with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}), \
                        mock.patch('urllib.request.build_opener', return_value=opener):
                    code, stdout, stderr = self.invoke(module, self.args(module, out) + ['--provider', 'minimax'])
                self.assertEqual(code, 2 if failure else 0, stderr)
                self.assertNotIn(SENTINEL, stdout + stderr)
                for file in self.root.glob('*.json*'):
                    self.assertNotIn(SENTINEL, file.read_text())

    def test_cloud_opener_refuses_redirects_and_environment_proxies(self):
        from urllib.request import Request, ProxyHandler, HTTPRedirectHandler
        with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL,
                                         'https_proxy': 'http://example.com:8080'}), \
                mock.patch('urllib.request.build_opener') as build:
            trial_provider.cloud_model('minimax')
        handlers = build.call_args.args
        self.assertEqual(next(h for h in handlers if isinstance(h, ProxyHandler)).proxies, {})
        redirect = next(h for h in handlers if isinstance(h, HTTPRedirectHandler))
        for url in ('https://example.com', 'http://api.minimax.io', 'https://api.deepseek.com'):
            with self.assertRaises(trial_provider.TrialProviderError):
                redirect.redirect_request(Request('https://api.minimax.io/v1/chat/completions'),
                                          None, 302, 'redirect', {}, url)

    def test_default_refuses_cloud_and_arbitrary_hosts_without_transport(self):
        from service.network_guard import NetworkGuardError
        with mock.patch('urllib.request.urlopen') as transport:
            for url in ('https://api.minimax.io/v1', 'https://api.deepseek.com',
                        'https://example.com', 'http://10.0.0.1'):
                with self.assertRaises(NetworkGuardError):
                    prelabel.local_model(url)
        transport.assert_not_called()


if __name__ == '__main__':
    unittest.main()
