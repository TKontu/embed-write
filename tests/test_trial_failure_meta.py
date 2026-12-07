"""MV-14: whitelisted failure diagnostic ``last_failure_meta``; offline, synthetic credential sentinel."""
import io
import json
import os
import socket
import urllib.error
import unittest
from unittest import mock

from experiments import trial_provider as tp

SENTINEL = 'synthetic-credential-sentinel'
ENV = {'minimax': 'MINIMAX_API_KEY', 'deepseek': 'DEEPSEEK_API_KEY'}


def _body(obj):
    raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    return lambda *a, **k: io.BytesIO(raw)


def _raise(exc):
    def f(*a, **k):
        raise exc
    return f


class FailureMetaTest(unittest.TestCase):
    def model(self, side_effect, provider='minimax', **kw):
        opener = mock.Mock()
        opener.open.side_effect = side_effect
        with mock.patch.dict(os.environ, {ENV[provider]: SENTINEL}), \
                mock.patch('urllib.request.build_opener', return_value=opener):
            return tp.cloud_model(provider, **kw), opener

    def failing_call(self, side_effect, msg, **kw):
        model, _ = self.model(side_effect, **kw)
        self.assertIsNone(model.last_failure_meta)
        with self.assertRaises(tp.TrialProviderError) as cm:
            model('hi')
        self.assertIn(msg, str(cm.exception))
        return model.last_failure_meta, cm.exception

    def test_success_clears(self):
        replies = iter([_raise(socket.timeout('x')), _body({'choices': [{'message': {'content': 'ok'},
                                                                          'finish_reason': 'stop'}]})])
        model, _ = self.model(lambda *a, **k: next(replies)(*a, **k))
        with self.assertRaises(tp.TrialProviderError):
            model('hi')
        self.assertEqual(model.last_failure_meta['kind'], 'timeout')
        self.assertEqual(model('hi'), 'ok')
        self.assertIsNone(model.last_failure_meta)
        self.assertEqual(model.last_reply_meta['finish_reason'], 'stop')

    def test_length_keeps_usage_and_reasoning(self):
        usage = {'prompt_tokens': 10, 'completion_tokens': 4096, 'total_tokens': 4106,
                 'completion_tokens_details': {'reasoning_tokens': 4090}}
        meta, exc = self.failing_call(_body({'choices': [{'message': {'content': 'part', 'reasoning_content': 'r' * 7},
                                                  'finish_reason': 'length'}], 'usage': usage}),
                              'truncated or empty')
        self.assertTrue(exc.retryable)
        self.assertEqual(meta, {'kind': 'length', 'finish_reason': 'length', 'prompt_tokens': 10,
                                'completion_tokens': 4096, 'total_tokens': 4106, 'reasoning_tokens': 4090,
                                'content_chars': 4, 'reasoning_chars': 7})

    def test_empty_kind(self):
        meta, _ = self.failing_call(_body({'choices': [{'message': {'content': '<think>x</think>'},
                                                'finish_reason': 'stop'}], 'usage': {'reasoning_tokens': 5}}),
                            'truncated or empty')
        self.assertEqual(meta['kind'], 'empty')
        self.assertEqual(meta['finish_reason'], 'stop')
        self.assertEqual(meta['reasoning_tokens'], 5)

    def test_http_status(self):
        err = urllib.error.HTTPError('https://x.invalid', 429, 'busy ' + SENTINEL, {}, io.BytesIO(SENTINEL.encode()))
        meta, exc = self.failing_call(_raise(err), 'HTTP 429')
        self.assertEqual(meta, {'kind': 'http_status', 'http_status': 429, 'exception': 'HTTPError'})
        self.assertTrue(exc.retryable)

    def test_transport_kinds(self):
        cases = [(socket.timeout('t ' + SENTINEL), 'timeout'), (TimeoutError(), 'timeout'),
                 (urllib.error.URLError(socket.timeout()), 'timeout'),
                 (ConnectionResetError('r'), 'connection'), (urllib.error.URLError('refused'), 'connection'),
                 (RuntimeError(SENTINEL), 'other')]
        for exc, kind in cases:
            with self.subTest(exc=exc):
                meta, err = self.failing_call(_raise(exc), 'request failed')
                self.assertEqual(str(err), 'minimax trial request failed')
                self.assertEqual(meta['kind'], kind)
                self.assertEqual(meta['exception'], type(exc).__name__)
                self.assertNotIn(SENTINEL, json.dumps(meta))

    def test_not_json_and_invalid_content(self):
        meta, _ = self.failing_call(_body(b'<html>' + SENTINEL.encode()), 'request failed')
        self.assertEqual(meta['kind'], 'not_json')
        meta, _ = self.failing_call(_body({'choices': [{'message': {'content': None}, 'finish_reason': 'stop'}],
                                   'usage': {'completion_tokens': 3}}), 'request failed')
        self.assertEqual(meta['kind'], 'invalid_content')
        self.assertEqual(meta['completion_tokens'], 3)

    def test_no_choices_provider_codes(self):
        body = {'base_resp': {'status_code': 1002, 'status_msg': 'rate limit ' + SENTINEL},
                'id': 'x', 'choices': None}
        meta, _ = self.failing_call(_body(body), 'request failed')
        self.assertEqual(meta['kind'], 'no_choices')
        self.assertEqual(meta['provider_code'], 1002)
        self.assertEqual(meta['body_keys'], ['base_resp', 'choices', 'id'])
        meta, _ = self.failing_call(_body({'error': {'code': 'insufficient_quota', 'type': 'billing_error',
                                             'message': 'no ' + SENTINEL}}), 'request failed')
        self.assertEqual((meta['provider_code'], meta['provider_type']), ('insufficient_quota', 'billing_error'))
        self.assertEqual(meta['body_keys'], ['error'])

    def test_echoed_credential_leaves_no_trace(self):
        bad = SENTINEL + ' with space and a message'
        body = {SENTINEL: 1, 'ok_key': 2, bad: 3, 'error': {'code': bad, 'type': SENTINEL + '!' * 50,
                                                           'message': bad},
                'base_resp': {'status_code': bad, 'status_msg': bad},
                'usage': {'prompt_tokens': SENTINEL, 'completion_tokens': '12', 'total_tokens': 1.5,
                          'reasoning_tokens': True}}
        meta, exc = self.failing_call(_body(body), 'request failed')
        dumped = json.dumps(meta)
        self.assertNotIn('message', dumped)
        self.assertNotIn('space', dumped)
        self.assertNotIn(SENTINEL, str(exc))
        # _safe_token drops any string that contains the credential, so even this pattern-shaped sentinel is
        # never kept as a body key, code or type; only short pattern-matching names (ok_key, error) survive.
        self.assertNotIn('provider_code', meta)
        self.assertNotIn('provider_type', meta)
        for f in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'reasoning_tokens'):
            self.assertNotIn(f, meta)
        self.assertLessEqual(set(meta), {'kind', 'exception', 'body_keys', 'finish_reason'})
        self.assertTrue(all(k != bad for k in meta['body_keys']))

    def test_credential_never_kept_even_if_pattern_shaped(self):
        body = {SENTINEL: 1, 'error': {'code': SENTINEL, 'type': SENTINEL}}
        meta, _ = self.failing_call(_body(body), 'request failed')
        self.assertNotIn(SENTINEL, json.dumps(meta))

    def test_body_keys_capped(self):
        meta, _ = self.failing_call(_body({f'k{i:02d}': i for i in range(30)}), 'request failed')
        self.assertEqual(len(meta['body_keys']), 12)

    def test_only_whitelisted_keys(self):
        allowed = {'kind', 'http_status', 'exception', 'finish_reason', 'prompt_tokens', 'completion_tokens',
                   'total_tokens', 'reasoning_tokens', 'provider_code', 'provider_type', 'body_keys',
                   'reasoning_chars', 'content_chars'}
        meta, _ = self.failing_call(_body({'choices': [{'message': {'content': ''}, 'finish_reason': 'weird'}],
                                   'usage': {'prompt_tokens': 1, 'secret_tokens': 9}}), 'truncated')
        self.assertLessEqual(set(meta), allowed)
        self.assertEqual(meta['finish_reason'], 'other')


class ExtraBodyTest(unittest.TestCase):
    def test_default_off_and_passthrough(self):
        for extra, want in ((None, None), ({'thinking': {'type': 'disabled'}}, {'type': 'disabled'})):
            opener = mock.Mock()
            opener.open.side_effect = _body({'choices': [{'message': {'content': 'ok'}}]})
            with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}), \
                    mock.patch('urllib.request.build_opener', return_value=opener):
                kw = {} if extra is None else {'extra_body': extra}
                tp.cloud_model('minimax', **kw)('hi')
            sent = json.loads(opener.open.call_args[0][0].data)
            self.assertEqual(sent.get('thinking'), want)
            self.assertIs(sent['reasoning_split'], True)
        self.assertEqual(tp._REASONING_OFF['minimax'], {'reasoning_split': True})

    def test_extra_body_cannot_override_core_fields(self):
        with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}):
            for k in ('model', 'messages', 'max_tokens', 'temperature'):
                with self.assertRaises(tp.TrialProviderError):
                    tp.cloud_model('minimax', extra_body={k: 1})

    def test_extra_body_accepts_only_thinking(self):
        with mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL}):
            for k in ('stream', 'n', 'reasoning_split', 'max_completion_tokens', 'tools', 'thinkingx'):
                with self.subTest(key=k), self.assertRaises(tp.TrialProviderError):
                    tp.cloud_model('minimax', extra_body={k: 1})
            with self.assertRaises(tp.TrialProviderError):
                tp.cloud_model('minimax', extra_body={'thinking': {'type': 'disabled'}, 'stream': True})
            self.assertTrue(callable(tp.cloud_model('minimax', extra_body={'thinking': {'type': 'disabled'}})))
        self.assertIn("only the key 'thinking'", tp.cloud_model.__doc__)


if __name__ == '__main__':
    unittest.main()
