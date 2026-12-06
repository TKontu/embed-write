"""G-01.4 trial hardening: request shape, think stripping, status-coded errors, no auth retry.

Offline only: the opener is stubbed and the credential is a synthetic sentinel."""
import io
import json
import os
import urllib.error
import unittest
from unittest import mock

from experiments import prelabel, trial_provider
from tests.test_trial_providers import TrialProviderTest, SENTINEL

ENV = {'minimax': 'MINIMAX_API_KEY', 'deepseek': 'DEEPSEEK_API_KEY'}


def _reply(content, finish_reason=None):
    choice = {'message': {'content': content}}
    if finish_reason:
        choice['finish_reason'] = finish_reason
    return lambda *a, **k: io.BytesIO(json.dumps({'choices': [choice]}).encode())


def _http_error(code):
    def raise_(*a, **k):
        raise urllib.error.HTTPError('https://x.invalid', code, 'synthetic ' + SENTINEL, {},
                                     io.BytesIO(SENTINEL.encode()))
    return raise_


class HardeningTest(TrialProviderTest):
    def model(self, provider, side_effect):
        opener = mock.Mock()
        opener.open.side_effect = side_effect
        with mock.patch.dict(os.environ, {ENV[provider]: SENTINEL}), \
                mock.patch('urllib.request.build_opener', return_value=opener):
            return trial_provider.cloud_model(provider), opener

    def test_reply_meta_rejects_negative_token_counts(self):
        meta = trial_provider.reply_meta('stop', {
            'prompt_tokens': -1, 'completion_tokens': 3, 'total_tokens': -5})
        self.assertEqual(meta, {'finish_reason': 'stop', 'prompt_tokens': None,
                                'completion_tokens': 3, 'total_tokens': None})

    def test_reply_meta_accepts_only_non_negative_ints(self):
        for value in (0, 3, -1, True, False, 1.5, '3', None):
            with self.subTest(value=value):
                usage = dict.fromkeys(trial_provider.REPLY_META_FIELDS[1:], value)
                meta = trial_provider.reply_meta('stop', usage)
                expected = value if type(value) is int and value >= 0 else None
                for field in usage:
                    self.assertEqual(meta[field], expected)

    def test_request_carries_max_tokens_and_reasoning_off(self):
        expected = {'deepseek': ('thinking', {'type': 'disabled'}),
                    'minimax': ('reasoning_split', True)}
        for provider, (field, value) in expected.items():
            with self.subTest(provider=provider):
                model, opener = self.model(provider, _reply('ok'))
                model('hi')
                body = json.loads(opener.open.call_args[0][0].data)
                self.assertIsInstance(body['max_tokens'], int)
                self.assertGreater(body['max_tokens'], 0)
                self.assertEqual(body[field], value)

    def test_optional_reply_budget_default_unchanged(self):
        for budget, expected in ((None, trial_provider.MAX_TOKENS), (4096, 4096)):
            with self.subTest(budget=budget):
                opener = mock.Mock()
                opener.open.side_effect = _reply('ok')
                kwargs = {} if budget is None else {'max_tokens': budget}
                with mock.patch.dict(os.environ, {ENV['minimax']: SENTINEL}), \
                        mock.patch('urllib.request.build_opener', return_value=opener):
                    trial_provider.cloud_model('minimax', **kwargs)('hi')
                self.assertEqual(json.loads(opener.open.call_args[0][0].data)['max_tokens'], expected)
        self.assertEqual(trial_provider.MAX_TOKENS, 1024)

    def test_think_blocks_are_stripped(self):
        cases = {'<think>alpha? or beta?</think>\nalpha': 'alpha',
                 '<THINK>\nmaybe beta\n</THINK> alpha': 'alpha',
                 'alpha<think>beta beta': 'alpha',  # truncated, unclosed block
                 '<think>a</think> <think>beta</think>- fact': '- fact'}
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                model, _ = self.model('minimax', _reply(raw))
                self.assertEqual(model('hi'), want)

    def test_bare_closing_think_is_stripped(self):
        model, _ = self.model('minimax', _reply('reasoning</think>answer'))
        self.assertEqual(model('hi'), 'answer')

    def test_truncated_reply_raises(self):
        model, _ = self.model('deepseek', _reply('partial answer', 'length'))
        with self.assertRaisesRegex(trial_provider.TrialProviderError, 'truncated or empty'):
            model('hi')

    def test_empty_or_think_only_reply_raises(self):
        for raw in ('', '   ', '<think>only reasoning</think>', 'reasoning</think>  ', '<think>cut off'):
            with self.subTest(raw=raw):
                model, _ = self.model('minimax', _reply(raw, 'stop'))
                with self.assertRaisesRegex(trial_provider.TrialProviderError, 'truncated or empty'):
                    model('hi')

    def test_prelabel_think_reply_parses_same_label(self):
        for raw in ('alpha', '<think>could be beta, or gamma</think>alpha'):
            with self.subTest(raw=raw):
                model, _ = self.model('deepseek', _reply(raw))
                labels = ['alpha', 'beta', 'gamma']
                self.assertEqual(prelabel._label_within_budget(model, 'p', labels, 2, lambda s: None),
                                 ('alpha', 1))

    def test_g02_cli_output_has_no_think_text(self):
        from experiments import g02_generate, g02_notes
        for module in (g02_notes, g02_generate):
            with self.subTest(module=module.__name__):
                out = self.root / f'think-{module.__name__}.jsonl'
                def respond(req, **kwargs):
                    prompt = json.loads(req.data)['messages'][0]['content']
                    reply = '7' if prompt.startswith('Score') else '- synthetic fact'
                    return _reply('<think>SECRET-REASONING 99</think>' + reply)()
                opener = mock.Mock()
                opener.open.side_effect = respond
                with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}), \
                        mock.patch('urllib.request.build_opener', return_value=opener):
                    code, stdout, stderr = self.invoke(module, self.args(module, out) + ['--provider', 'minimax'])
                self.assertEqual(code, 0, stderr)
                for f in self.root.glob('think-*'):
                    self.assertNotIn('SECRET-REASONING', f.read_text())
                    self.assertNotIn('think>', f.read_text())

    def test_http_status_named_and_auth_not_retried(self):
        for code in (401, 403):
            with self.subTest(code=code):
                model, opener = self.model('minimax', _http_error(code))
                sleeps = []
                with self.assertRaises(trial_provider.TrialProviderError) as cm:
                    prelabel._label_within_budget(model, 'p', ['alpha'], 3, sleeps.append)
                self.assertIn(f'HTTP {code}', str(cm.exception))
                self.assertNotIn(SENTINEL, str(cm.exception))
                self.assertEqual(opener.open.call_count, 1)
                self.assertEqual(sleeps, [])

    def test_5xx_keeps_retry(self):
        model, opener = self.model('deepseek', _http_error(503))
        sleeps = []
        with self.assertRaisesRegex(trial_provider.TrialProviderError, 'HTTP 503'):
            prelabel._label_within_budget(model, 'p', ['alpha'], 2, sleeps.append)
        self.assertEqual(opener.open.call_count, 3)
        self.assertEqual(len(sleeps), 2)

    def test_failed_notes_trial_removes_fresh_sections_out(self):
        from experiments import g02_notes
        out, sec = self.root / 'n.jsonl', self.root / 'sections.jsonl'
        opener = mock.Mock()
        opener.open.side_effect = _http_error(401)
        with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}), \
                mock.patch('urllib.request.build_opener', return_value=opener):
            code, _, stderr = self.invoke(g02_notes, self.args(g02_notes, out) +
                                          ['--provider', 'minimax', '--sections-out', str(sec)])
        self.assertEqual(code, 2)
        self.assertIn('HTTP 401', stderr)
        self.assertFalse(sec.exists())


def load_tests(loader, tests, pattern):
    # Reuse the fixtures of TrialProviderTest without rerunning its tests here.
    names = sorted(n for n in vars(HardeningTest) if n.startswith('test_'))
    return unittest.TestSuite(HardeningTest(n) for n in names)

if __name__ == '__main__':
    unittest.main()
