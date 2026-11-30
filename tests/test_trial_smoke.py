"""R286 smoke CLI contracts; stubbed opener, synthetic data, no network."""
import contextlib
import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from experiments import trial_smoke

SENTINEL = 'synthetic-credential-sentinel'


def reply(content, finish='stop', **msg):
    return json.dumps({'choices': [{'finish_reason': finish, 'message': {'content': content, **msg}}],
                       'usage': {'prompt_tokens': 30, 'completion_tokens': 3, 'total_tokens': 33,
                                 'completion_tokens_details': {'reasoning_tokens': 2}}}).encode()


class _Resp(io.BytesIO):
    status = 200


def factory(body=None, error=None, sent=None):
    class Opener:
        def open(self, req, timeout=None):
            if sent is not None:
                sent.append(json.loads(req.data))
            if error:
                raise urllib.error.HTTPError(req.full_url, error, 'x', {}, io.BytesIO(SENTINEL.encode()))
            return _Resp(body)
    return lambda *handlers: Opener()


class TrialSmokeTest(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {'MINIMAX_API_KEY': SENTINEL, 'DEEPSEEK_API_KEY': SENTINEL})
        p.start()
        self.addCleanup(p.stop)

    def test_ok_summary_fields(self):
        sent = []
        out = trial_smoke.run('minimax', factory(reply('<think>x</think>finding', reasoning_details=[{'t': 1}]),
                                                 sent=sent))
        self.assertEqual(out['outcome'], 'ok')
        self.assertEqual(out['http'], 200)
        self.assertEqual(out['model'], 'MiniMax-M3')
        self.assertEqual(out['finish_reason'], 'stop')
        self.assertEqual(out['usage']['reasoning_tokens'], 2)
        self.assertTrue(out['reasoning_field'])
        self.assertTrue(out['think_text'])
        self.assertEqual((out['reply_len'], out['reply_head']), (7, 'finding'))
        self.assertEqual(sent[0]['messages'][0]['content'], trial_smoke.PROMPT)

    def test_reply_head_capped(self):
        out = trial_smoke.run('deepseek', factory(reply('a' * 500)))
        self.assertEqual(len(out['reply_head']), 200)
        self.assertEqual(out['reply_len'], 500)

    def test_http_error_and_no_secret_printed(self):
        out = trial_smoke.run('deepseek', factory(error=400))
        self.assertEqual(out['http'], 400)
        self.assertIn('HTTP 400', out['outcome'])
        self.assertNotIn(SENTINEL, repr(out))

    def test_main_prints_lines_without_key(self):
        stdout = io.StringIO()
        with mock.patch.object(trial_smoke, 'run', return_value={'provider': 'deepseek', 'outcome': 'ok'}), \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(trial_smoke.main(['--provider', 'deepseek']), 0)
        self.assertIn('outcome: ok', stdout.getvalue())
        self.assertNotIn(SENTINEL, stdout.getvalue())

    def test_truncated_reply_reported(self):
        out = trial_smoke.run('deepseek', factory(reply('fin', finish='length')))
        self.assertIn('truncated', out['outcome'])
        self.assertEqual(out['finish_reason'], 'length')


if __name__ == '__main__':
    unittest.main()
