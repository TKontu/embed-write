"""G-01.4 per-item finish reason and token usage (R288). Synthetic data, offline transports only."""
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from experiments import prelabel, trial_provider
from service.genre import load_genre

GENRE = load_genre(os.path.join(os.path.dirname(__file__), 'fixtures', 'genre_synthetic.json'))
MOVE = GENRE['moves'][0]['id']
ITEMS = [{'sentence_id': f's{i}', 'doc_id': 'd', 'section_type': 'intro',
          'text': f'Synthetic sentence {i}.', 'context': ''} for i in range(2)]
FIELDS = ('finish_reason', 'prompt_tokens', 'completion_tokens', 'total_tokens')


def reply(usage=True, finish='stop'):
    body = {'choices': [{'message': {'content': MOVE}, 'finish_reason': finish}]}
    if usage:
        body['usage'] = {'prompt_tokens': 100, 'completion_tokens': 2, 'total_tokens': 102}
    return lambda *a, **k: io.BytesIO(json.dumps(body).encode())


class ReplyMetaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, 'labels.jsonl')

    def _cloud(self, respond):
        opener = mock.Mock()
        opener.open.side_effect = respond
        with mock.patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'synthetic-key'}), \
                mock.patch('urllib.request.build_opener', return_value=opener):
            model = trial_provider.cloud_model('deepseek')
            return prelabel.prelabel(ITEMS, GENRE, model, out_path=self.out)

    def test_cloud_records_store_finish_reason_and_tokens_and_summary_totals(self):
        recs = self._cloud(reply())
        for r in recs:
            self.assertEqual(r['label'], MOVE)
            self.assertEqual((r['finish_reason'], r['prompt_tokens'], r['completion_tokens'],
                              r['total_tokens']), ('stop', 100, 2, 102))
        s = prelabel.summarize(ITEMS, recs)
        self.assertEqual(s['finish_reasons'], {'stop': 2})
        self.assertEqual(s['tokens'], {'prompt_tokens': 200, 'completion_tokens': 4,
                                       'total_tokens': 204, 'items_with_usage': 2})
        self.assertTrue(s['exactly_one_label_each'])

    def test_cloud_reply_without_usage_stores_null_tokens(self):
        recs = self._cloud(reply(usage=False))
        for r in recs:
            self.assertEqual(r['finish_reason'], 'stop')
            self.assertIsNone(r['total_tokens'])
        self.assertEqual(prelabel.summarize(ITEMS, recs)['tokens']['items_with_usage'], 0)

    def test_plain_callable_fields_null_and_summary_counts_null(self):
        model = lambda prompt: MOVE  # loopback/local shape: plain string reply
        recs = prelabel.prelabel(ITEMS, GENRE, model, out_path=self.out)
        for r in recs:
            for f in FIELDS:
                self.assertIn(f, r)
                self.assertIsNone(r[f])
        s = prelabel.summarize(ITEMS, recs)
        self.assertEqual(s['finish_reasons'], {'null': 2})
        self.assertEqual(s['tokens']['total_tokens'], 0)

    def test_summary_of_old_records_without_fields(self):
        recs = [{'sentence_id': 's0', 'label': MOVE}, {'sentence_id': 's1', 'label': MOVE}]
        s = prelabel.summarize(ITEMS, recs)
        self.assertEqual(s['finish_reasons'], {'null': 2})
        self.assertEqual(s['tokens']['items_with_usage'], 0)


def body(content=MOVE, finish='stop', usage=(100, 2, 102)):
    b = {'choices': [{'message': {'content': content}, 'finish_reason': finish}]}
    if usage is not None:
        b['usage'] = dict(zip(FIELDS[1:], usage))
    return io.BytesIO(json.dumps(b).encode())


class R289MetaHardeningTests(unittest.TestCase):
    setUp = ReplyMetaTests.setUp
    _cloud = ReplyMetaTests._cloud

    def test_finish_reason_normalised_to_allowlist(self):
        cases = [('stop', 'stop'), ('length', 'length'), ('content_filter', 'content_filter'),
                 ('tool_calls', 'tool_calls'), ('function_call', 'function_call'),
                 ('sk-secret-' + 'x' * 500, 'other'), ('STOP ', 'other'), ('null', 'other'),
                 ('', None), (None, None), (7, None), (['stop'], None)]
        for raw, want in cases:
            self.assertEqual(trial_provider.reply_meta(raw, None)['finish_reason'], want, raw)

    def test_secret_finish_reason_never_reaches_record_or_summary(self):
        secret = 'synthetic-key leaked ' + 'y' * 300
        recs = self._cloud(lambda *a, **k: body(finish=secret))
        for r in recs:
            self.assertEqual(r['finish_reason'], 'other')
        s = prelabel.summarize(ITEMS, recs)
        self.assertEqual(s['finish_reasons'], {'other': 2})
        self.assertNotIn('leaked', json.dumps(s) + open(self.out).read())

    def test_tokens_summed_over_invalid_retried_replies(self):
        seq = iter([body(content='nonsense', usage=(10, 1, 11)),
                    body(usage=(20, 2, 22)),
                    body(usage=(5, 1, 6))])
        recs = self._cloud(lambda *a, **k: next(seq))
        r0, r1 = recs
        self.assertEqual(r0['attempts'], 2)
        self.assertEqual((r0['prompt_tokens'], r0['completion_tokens'], r0['total_tokens'],
                          r0['replies_with_usage'], r0['finish_reason']), (30, 3, 33, 2, 'stop'))
        self.assertEqual((r1['total_tokens'], r1['replies_with_usage']), (6, 1))

    def test_raising_attempt_counts_no_usage_and_stale_meta_not_reused(self):
        import urllib.error
        def http_500():
            raise urllib.error.HTTPError('u', 500, 'x', {}, None)
        seq = iter([body(usage=(10, 1, 11)), 'raise', body(usage=None)])
        def respond(*a, **k):
            v = next(seq)
            if v == 'raise':
                http_500()
            return v
        with mock.patch('time.sleep'):
            opener = mock.Mock()
            opener.open.side_effect = respond
            with mock.patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'synthetic-key'}), \
                    mock.patch('urllib.request.build_opener', return_value=opener):
                model = trial_provider.cloud_model('deepseek')
                recs = prelabel.prelabel(ITEMS, GENRE, model, out_path=self.out,
                                         sleep=lambda s: None)
        self.assertEqual(recs[0]['total_tokens'], 11)
        self.assertEqual(recs[1]['attempts'], 2)
        self.assertIsNone(recs[1]['total_tokens'])
        self.assertEqual(recs[1]['replies_with_usage'], 0)
        self.assertEqual(recs[1]['finish_reason'], 'stop')

    def test_plain_callable_replies_with_usage_zero(self):
        recs = prelabel.prelabel(ITEMS, GENRE, lambda p: MOVE, out_path=self.out)
        self.assertEqual([r['replies_with_usage'] for r in recs], [0, 0])
        self.assertIsNone(recs[0]['total_tokens'])

    def test_summary_counts_null_and_other_separately(self):
        recs = [{'sentence_id': 's0', 'label': MOVE, 'finish_reason': None},
                {'sentence_id': 's1', 'label': MOVE, 'finish_reason': 'other'}]
        self.assertEqual(prelabel.summarize(ITEMS, recs)['finish_reasons'],
                         {'null': 1, 'other': 1})


class R290LegacyMetaTests(unittest.TestCase):
    def test_summary_normalises_legacy_finish_reasons(self):
        cases = [(v, v) for v in sorted(trial_provider.FINISH_REASONS)] + [
            ('other', 'other'), ('synthetic arbitrary provider text', 'other'),
            ('null', 'other'), ('STOP ', 'other'), ('', 'null'), (None, 'null'),
            (7, 'null'), (True, 'null'), (['stop'], 'null'), ({}, 'null')]
        for raw, want in cases:
            with self.subTest(raw=raw):
                rec = {'sentence_id': 's0', 'label': MOVE, 'finish_reason': raw}
                self.assertEqual(prelabel.summarize(ITEMS[:1], [rec])['finish_reasons'],
                                 {want: 1})

    def test_returned_reply_counts_only_nonnegative_integer_tokens(self):
        for raw in (-1, True, False, 1.5, '2', [], {}, None, 0, 3):
            with self.subTest(raw=raw):
                model = mock.Mock(last_reply_meta=dict.fromkeys(FIELDS[1:], raw))
                acc = prelabel._new_meta()
                prelabel._add_reply_meta(acc, model)
                valid = type(raw) is int and raw >= 0
                self.assertEqual({f: acc[f] for f in FIELDS[1:]},
                                 dict.fromkeys(FIELDS[1:], raw if valid else None))
                self.assertEqual(acc['replies_with_usage'], int(valid))

    def test_summary_counts_only_nonnegative_integer_tokens(self):
        for raw in (-1, True, False, 1.5, '2', [], {}, None, 0, 3):
            for field in FIELDS[1:]:
                with self.subTest(raw=raw, field=field):
                    recs = [{'sentence_id': 's0', 'label': MOVE,
                             **dict.fromkeys(FIELDS[1:], 5)},
                            {'sentence_id': 's1', 'label': MOVE, field: raw}]
                    valid = type(raw) is int and raw >= 0
                    want = dict.fromkeys(FIELDS[1:], 5)
                    want[field] += raw if valid else 0
                    want['items_with_usage'] = 1 + int(field == 'total_tokens' and valid)
                    self.assertEqual(prelabel.summarize(ITEMS, recs)['tokens'], want)


if __name__ == '__main__':
    unittest.main()
