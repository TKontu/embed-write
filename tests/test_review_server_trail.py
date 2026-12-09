"""RS-12: restore and retire leave a submission record; restore checks the page build."""

import json
import unittest

from tests import test_review_server as base

OTHER = 'c' * 64


class TrailTests(unittest.TestCase):
    MARK = base.WithdrawnAnswerTests.MARK
    BUILD = base.WithdrawnAnswerTests.BUILD
    UNLISTED = base.WithdrawnAnswerTests.UNLISTED
    setUp = base.ReviewServerTests.setUp
    cli = base.ReviewServerTests.cli
    for _name in ('seed', 'digest', 'copies', 'snapshot', 'clean', 'ok', 'refused'):
        locals()[_name] = getattr(base.WithdrawnAnswerTests, _name)
    del _name

    def page(self, build):
        (self.root / 'pages/alpha.html').write_text(
            f'<script>const initial={{"page_sha256": "{build}", "page": "alpha"}};</script>')

    def records(self):
        out = []
        for path in sorted((self.root / 'history').glob('2*.json')):
            record = json.loads(path.read_text())
            if 'operator' in record:
                self.assertRegex(path.name, rf"^[0-9]{{8}}T[0-9]{{6}}\.[0-9]{{6}}Z-{record['page_id']}-[0-9]+\.json$")
                out.append(record)
        return out

    def test_restore_writes_submission_record(self):
        self.page(self.BUILD)
        name = self.snapshot(page='alpha')
        self.assertIn('applied=1', self.ok('restore', '--page', 'alpha', '--snapshot', name, '--go'))
        [record] = self.records()
        self.assertEqual(set(record), {'page_id', 'received_at', 'answer', 'operator'})
        self.assertEqual(record['page_id'], 'alpha')
        self.assertEqual(record['operator'], {'action': 'restore', 'snapshot': name})
        self.assertEqual(record['answer'], {'q': 'old ' + self.MARK, 'page_sha256': self.BUILD})
        self.assertEqual(json.loads((self.root / 'answers.json').read_text())['alpha'], record['answer'])

    def test_restore_of_another_build_is_refused(self):
        self.seed()
        self.page(OTHER)
        name = self.snapshot(page='alpha')
        for go in ((), ('--go',)):
            self.assertIn('another build', self.refused('restore', '--page', 'alpha', '--snapshot', name, *go))
            self.refused('restore', '--page', 'alpha', self.UNLISTED, '--snapshot', name, *go)

    def test_restore_refuses_missing_build_identity(self):
        self.page(self.BUILD)
        bare = self.snapshot(page='alpha', answer={'q': self.MARK})
        for go in ((), ('--go',)):
            self.assertIn('no page-build', self.refused('restore', '--page', 'alpha', '--snapshot', bare, *go))
        (self.root / 'pages/alpha.html').write_text('<p>no build</p>')
        good = self.snapshot(page='alpha', name='20260101T000000.000002Z-alpha-0.json')
        for go in ((), ('--go',)):
            self.refused('restore', '--page', 'alpha', '--snapshot', good, *go)
        (self.root / 'pages/alpha.html').unlink()
        self.refused('restore', '--page', 'alpha', '--snapshot', good, '--go')

    def test_unlisted_page_needs_flag_and_readable_build(self):
        name = self.snapshot()
        for go in ((), ('--go',)):
            self.assertIn('not listed', self.refused('restore', '--page', 'gone', '--snapshot', name, *go))
        bare = self.snapshot(answer={'q': 1}, name='20260101T000000.000003Z-gone-0.json')
        self.refused('restore', '--page', 'gone', self.UNLISTED, '--snapshot', bare, '--go')
        self.ok('restore', '--page', 'gone', self.UNLISTED, '--snapshot', name, '--go')
        self.assertEqual([r['operator']['action'] for r in self.records()], ['restore'])

    def test_retire_writes_retraction_record(self):
        raw = json.dumps({'gone': {'q': self.MARK, 'page_sha256': self.BUILD}, 'old': {}}).encode()
        (self.root / 'answers.json').write_bytes(raw)
        self.ok('retire', '--page', 'gone', '--go')
        [record] = self.records()
        self.assertEqual(record['page_id'], 'gone')
        self.assertIsNone(record['answer'])
        self.assertEqual(record['operator'], {'action': 'retire', 'page_sha256': self.BUILD})
        self.assertEqual(self.copies(), [raw])
        self.ok('retire', '--page', 'gone', '--go')  # nothing left: no second record
        self.assertEqual(len(self.records()), 1)

    def test_dry_runs_write_nothing(self):
        self.seed()
        self.page(self.BUILD)
        name = self.snapshot(page='alpha')
        gone = self.snapshot()
        before = self.digest()
        self.ok('restore', '--page', 'alpha', '--snapshot', name)
        self.ok('restore', '--page', 'gone', self.UNLISTED, '--snapshot', gone)
        self.ok('retire', '--page', 'gone')
        self.assertEqual(self.digest(), before)
        self.assertEqual(self.records(), [])

    def test_operator_record_is_not_a_restorable_snapshot(self):
        self.page(self.BUILD)
        self.ok('restore', '--page', 'alpha', '--snapshot', self.snapshot(page='alpha'), '--go')
        path = next(p for p in (self.root / 'history').glob('2*.json') if 'operator' in p.read_text())
        self.refused('restore', '--page', 'alpha', '--snapshot', path.name, '--go')


if __name__ == '__main__':
    unittest.main()
